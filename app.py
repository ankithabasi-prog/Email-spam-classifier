import csv, io, json, os, re
from collections import Counter
from datetime import date, datetime, timedelta
from functools import wraps

import joblib
import pandas as pd
from flask import Flask, Response, abort, flash, redirect, render_template, request, url_for
from flask_login import LoginManager, UserMixin, current_user, login_required, login_user, logout_user
from flask_sqlalchemy import SQLAlchemy
from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer
from markupsafe import Markup, escape
from werkzeug.security import check_password_hash, generate_password_hash

import gen_sample
import ml

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR, MODEL_DIR = os.path.join(BASE, "data"), os.path.join(BASE, "models")
app = Flask(__name__)
app.config.update(SECRET_KEY=os.environ.get("SECRET_KEY", "change-me-in-production"),
                  SQLALCHEMY_DATABASE_URI="sqlite:///" + os.path.join(BASE, "spam.db"),
                  MAX_CONTENT_LENGTH=16 * 1024 * 1024)
db = SQLAlchemy(app)
lm = LoginManager(app)
lm.login_view = "login"
tokens = URLSafeTimedSerializer(app.config["SECRET_KEY"])


# ---------------- Models ----------------
class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(40), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    pw = db.Column(db.String(255), nullable=False)
    is_admin = db.Column(db.Boolean, default=False)
    active = db.Column(db.Boolean, default=True)
    created = db.Column(db.DateTime, default=datetime.utcnow)

    @property
    def is_active(self):
        return self.active


class Analysis(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False)
    sender = db.Column(db.String(200), default="")
    subject = db.Column(db.String(300), default="")
    body = db.Column(db.Text, default="")
    label = db.Column(db.String(20))
    score = db.Column(db.Float)
    details = db.Column(db.Text, default="{}")
    batch = db.Column(db.String(30))
    created = db.Column(db.DateTime, default=datetime.utcnow)
    user = db.relationship("User", backref="analyses")
    feedbacks = db.relationship("Feedback", backref="analysis", order_by="Feedback.id.desc()", cascade="all,delete")

    @property
    def d(self):
        return json.loads(self.details or "{}")


class Feedback(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    analysis_id = db.Column(db.Integer, db.ForeignKey("analysis.id"), nullable=False)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id"))
    is_correct = db.Column(db.Boolean)
    correct_label = db.Column(db.String(20))
    comment = db.Column(db.String(500), default="")
    created = db.Column(db.DateTime, default=datetime.utcnow)
    user = db.relationship("User")


class Dataset(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(120))
    path = db.Column(db.String(300))
    rows = db.Column(db.Integer)
    spam_rows = db.Column(db.Integer)
    created = db.Column(db.DateTime, default=datetime.utcnow)


class ModelRun(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    algo = db.Column(db.String(30))
    dataset_name = db.Column(db.String(120))
    metrics = db.Column(db.Text, default="{}")
    path = db.Column(db.String(300), default="")
    active = db.Column(db.Boolean, default=False)
    created = db.Column(db.DateTime, default=datetime.utcnow)

    @property
    def m(self):
        return json.loads(self.metrics or "{}")


class Notification(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id"))
    msg = db.Column(db.String(300))
    read = db.Column(db.Boolean, default=False)
    created = db.Column(db.DateTime, default=datetime.utcnow)


@lm.user_loader
def load_user(uid):
    return db.session.get(User, int(uid))


def admin_required(f):
    @wraps(f)
    @login_required
    def w(*a, **k):
        if not current_user.is_admin:
            abort(403)
        return f(*a, **k)
    return w


def notify(user_id, msg):
    db.session.add(Notification(user_id=user_id, msg=msg))


@app.context_processor
def inject():
    n = Notification.query.filter_by(user_id=current_user.id, read=False).count() if current_user.is_authenticated else 0
    return {"unread": n}


@app.template_filter("hl")
def hl(text, stems):
    out, last = [], 0
    for m in re.finditer(r"[A-Za-z]{2,}", text or ""):
        out.append(escape(text[last:m.start()]))
        w = escape(m.group(0))
        out.append(Markup("<mark>") + w + Markup("</mark>") if ml.stem(m.group(0).lower()) in stems else w)
        last = m.end()
    out.append(escape((text or "")[last:]))
    return Markup("").join(out)


# ---------------- Model management ----------------
_cache = {}


def get_pipe():
    run = ModelRun.query.filter_by(active=True).first()
    if not run:
        abort(503, "No active model. An admin must train and activate one.")
    if _cache.get("id") != run.id:
        _cache.update(id=run.id, pipe=joblib.load(run.path))
    return _cache["pipe"]


def train_run(name, df, algo, activate=False):
    run = ModelRun(algo=algo, dataset_name=name)
    db.session.add(run)
    db.session.flush()
    run.path = os.path.join(MODEL_DIR, f"model_{run.id}.joblib")
    run.metrics = json.dumps(ml.train(df, algo, run.path))
    if activate:
        activate_run(run)
    db.session.commit()
    return run


def activate_run(run):
    ModelRun.query.update({"active": False})
    run.active = True
    _cache.clear()
    for u in User.query.all():
        notify(u.id, f"System update: model #{run.id} ({run.algo}, accuracy {run.m.get('accuracy', 0):.1%}) is now active.")


def bootstrap():
    db.create_all()
    if not User.query.filter_by(is_admin=True).first():
        db.session.add(User(username="admin", email=os.environ.get("ADMIN_EMAIL", "admin@example.com"),
                            pw=generate_password_hash(os.environ.get("ADMIN_PASSWORD", "admin12345")), is_admin=True))
        db.session.commit()
    if not Dataset.query.first():
        df = gen_sample.make()
        path = os.path.join(DATA_DIR, "sample_dataset.csv")
        df.to_csv(path, index=False)
        db.session.add(Dataset(name="sample_dataset.csv", path=path, rows=len(df), spam_rows=int(df.label.sum())))
        train_run("sample_dataset.csv", df, "logistic_regression", activate=True)


def run_analysis(user, subject, body, sender, batch=None):
    r = ml.predict(subject, body, sender, get_pipe())
    a = Analysis(user_id=user.id, sender=sender, subject=subject, body=body, label=r["label"],
                 score=r["score"], details=json.dumps(r["details"]), batch=batch)
    db.session.add(a)
    return a


# ---------------- Auth ----------------
@app.route("/")
def index():
    return redirect(url_for("dashboard" if current_user.is_authenticated else "login"))


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        u, e, p = (request.form.get(k, "").strip() for k in ("username", "email", "password"))
        if len(p) < 8 or not u or "@" not in e:
            flash("Enter a username, a valid email, and a password of at least 8 characters.", "err")
        elif User.query.filter((User.username == u) | (User.email == e.lower())).first():
            flash("That username or email is already registered.", "err")
        else:
            user = User(username=u, email=e.lower(), pw=generate_password_hash(p))
            db.session.add(user)
            db.session.commit()
            notify(user.id, "Welcome to SpamGuard. Analyze your first email to get started.")
            db.session.commit()
            login_user(user)
            return redirect(url_for("dashboard"))
    return render_template("auth.html", kind="register")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        u = User.query.filter_by(email=request.form.get("email", "").strip().lower()).first()
        if u and u.active and check_password_hash(u.pw, request.form.get("password", "")):
            login_user(u)
            return redirect(request.args.get("next") or url_for("dashboard"))
        flash("Email or password is incorrect, or the account is disabled.", "err")
    return render_template("auth.html", kind="login")


@app.route("/logout")
@login_required
def logout():
    logout_user()
    return redirect(url_for("login"))


@app.route("/forgot", methods=["GET", "POST"])
def forgot():
    if request.method == "POST":
        u = User.query.filter_by(email=request.form.get("email", "").strip().lower()).first()
        if u:  # No mail server configured: the link is shown on screen (dev mode). Swap for SMTP in production.
            link = url_for("reset", token=tokens.dumps(u.email, salt="reset"), _external=True)
            flash(f"Reset link (valid 1 hour): {link}", "ok")
        else:
            flash("If that email is registered, a reset link has been created.", "ok")
    return render_template("auth.html", kind="forgot")


@app.route("/reset/<token>", methods=["GET", "POST"])
def reset(token):
    try:
        email = tokens.loads(token, salt="reset", max_age=3600)
    except (BadSignature, SignatureExpired):
        flash("This reset link is invalid or has expired.", "err")
        return redirect(url_for("forgot"))
    if request.method == "POST":
        p = request.form.get("password", "")
        if len(p) < 8:
            flash("Password must be at least 8 characters.", "err")
        else:
            User.query.filter_by(email=email).first().pw = generate_password_hash(p)
            db.session.commit()
            flash("Password updated. You can log in now.", "ok")
            return redirect(url_for("login"))
    return render_template("auth.html", kind="reset")


# ---------------- Stats helper ----------------
def stats_for(rows):
    days = [date.today() - timedelta(days=i) for i in range(13, -1, -1)]
    per = {d: [0, 0] for d in days}
    buckets, terms = [0] * 5, Counter()
    for r in rows:
        d = r.created.date()
        if d in per:
            per[d][0 if r.label == "Spam" else 1] += 1
        buckets[min(int(r.score * 5), 4)] += 1
        if r.label == "Spam":
            terms.update(e["term"] for e in r.d.get("explain", []) if e["weight"] > 0)
    spam = sum(r.label == "Spam" for r in rows)
    return {"total": len(rows), "spam": spam, "ham": len(rows) - spam,
            "rate": round(100 * spam / len(rows), 1) if rows else 0,
            "days": [d.strftime("%d %b") for d in days], "d_spam": [per[d][0] for d in days],
            "d_ham": [per[d][1] for d in days], "buckets": buckets, "terms": terms.most_common(10)}


# ---------------- User pages ----------------
@app.route("/dashboard")
@login_required
def dashboard():
    q = Analysis.query.filter_by(user_id=current_user.id)
    return render_template("dashboard.html", s=stats_for(q.all()), recent=q.order_by(Analysis.id.desc()).limit(6).all())


@app.route("/stats")
@login_required
def stats():
    return render_template("stats.html", s=stats_for(Analysis.query.filter_by(user_id=current_user.id).all()))


@app.route("/analyze", methods=["GET", "POST"])
@login_required
def analyze():
    if request.method == "POST":
        subject, body, sender = (request.form.get(k, "").strip() for k in ("subject", "body", "sender"))
        if not (subject or body):
            flash("Enter a subject or message to analyze.", "err")
        else:
            a = run_analysis(current_user, subject, body, sender)
            db.session.commit()
            notify(current_user.id, f"Analysis #{a.id} finished: {a.label} ({a.score:.0%} spam score).")
            db.session.commit()
            return redirect(url_for("result", id=a.id))
    return render_template("analyze.html")


def own_or_404(id):
    a = db.get_or_404(Analysis, id)
    if a.user_id != current_user.id and not current_user.is_admin:
        abort(404)
    return a


@app.route("/analysis/<int:id>")
@login_required
def result(id):
    a = own_or_404(id)
    d = a.d
    stems = {e["term"] for e in d.get("explain", []) if e["weight"] > 0} | {
        k for g in d.get("keywords", []) for m in g["matches"] for w in m.split() if w not in ml.STOP and (k := ml.stem(w))}
    stems |= {w for t in list(stems) for w in t.split()}
    return render_template("result.html", a=a, d=d, stems=stems)


@app.post("/analysis/<int:id>/feedback")
@login_required
def feedback(id):
    a = own_or_404(id)
    ok = request.form.get("correct") == "yes"
    fixed = a.label if ok else ("Not Spam" if a.label == "Spam" else "Spam")
    db.session.add(Feedback(analysis_id=a.id, user_id=current_user.id, is_correct=ok, correct_label=fixed,
                            comment=request.form.get("comment", "")[:500]))
    db.session.commit()
    flash("Thanks. Your feedback was saved." + ("" if ok else f" Marked as {fixed}."), "ok")
    return redirect(url_for("result", id=id))


@app.route("/bulk", methods=["GET", "POST"])
@login_required
def bulk():
    if request.method == "POST":
        f = request.files.get("file")
        if not f or not f.filename.lower().endswith(".csv"):
            flash("Choose a .csv file.", "err")
            return render_template("bulk.html")
        try:
            df = pd.read_csv(f, encoding="utf-8", encoding_errors="replace")
            df.columns = [c.strip().lower() for c in df.columns]
            col = next((c for c in ("message", "body", "text", "v2") if c in df), None)
            if col is None:
                raise ValueError("CSV needs a 'message' (or body/text) column.")
        except Exception as e:
            flash(f"Could not read the CSV: {e}", "err")
            return render_template("bulk.html")
        batch, n = datetime.utcnow().strftime("%y%m%d%H%M%S"), 0
        for _, r in df.head(500).iterrows():
            run_analysis(current_user, str(r.get("subject", "") if pd.notna(r.get("subject", "")) else ""),
                         str(r[col]), str(r.get("sender", "") if pd.notna(r.get("sender", "")) else ""), batch)
            n += 1
        notify(current_user.id, f"Bulk analysis finished: {n} emails classified.")
        db.session.commit()
        flash(f"Classified {n} emails" + (" (first 500 rows only)." if len(df) > 500 else "."), "ok")
        return redirect(url_for("history", batch=batch))
    return render_template("bulk.html")


def filtered(args):
    q = Analysis.query.filter_by(user_id=current_user.id)
    if args.get("q"):
        like = f"%{args['q']}%"
        q = q.filter(Analysis.subject.ilike(like) | Analysis.body.ilike(like) | Analysis.sender.ilike(like))
    if args.get("label") in ("Spam", "Not Spam"):
        q = q.filter_by(label=args["label"])
    if args.get("batch"):
        q = q.filter_by(batch=args["batch"])
    try:
        if args.get("from"):
            q = q.filter(Analysis.created >= datetime.strptime(args["from"], "%Y-%m-%d"))
        if args.get("to"):
            q = q.filter(Analysis.created < datetime.strptime(args["to"], "%Y-%m-%d") + timedelta(days=1))
        if args.get("min"):
            q = q.filter(Analysis.score >= float(args["min"]) / 100)
        if args.get("max"):
            q = q.filter(Analysis.score <= float(args["max"]) / 100)
    except ValueError:
        flash("Ignored an invalid filter value.", "err")
    return q.order_by(Analysis.id.desc())


@app.route("/history")
@login_required
def history():
    p = filtered(request.args).paginate(page=request.args.get("page", 1, type=int), per_page=15, error_out=False)
    qs = {k: v for k, v in request.args.items() if k != "page"}
    return render_template("history.html", p=p, qs=qs)


@app.route("/history/export")
@login_required
def export():
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["id", "date", "sender", "subject", "label", "spam_score"])
    for a in filtered(request.args):
        w.writerow([a.id, a.created.isoformat(timespec="seconds"), a.sender, a.subject, a.label, a.score])
    return Response(buf.getvalue(), mimetype="text/csv", headers={"Content-Disposition": "attachment; filename=history.csv"})


@app.post("/analysis/<int:id>/delete")
@login_required
def delete_analysis(id):
    db.session.delete(own_or_404(id))
    db.session.commit()
    flash("Analysis deleted.", "ok")
    return redirect(url_for("history"))


@app.route("/notifications")
@login_required
def notifications():
    items = Notification.query.filter_by(user_id=current_user.id).order_by(Notification.id.desc()).limit(60).all()
    html = render_template("notifications.html", items=items)
    Notification.query.filter_by(user_id=current_user.id, read=False).update({"read": True})
    db.session.commit()
    return html


# ---------------- Admin ----------------
@app.route("/admin")
@admin_required
def admin():
    return render_template("admin.html", users=User.query.all(),
                           counts={"users": User.query.count(), "analyses": Analysis.query.count(),
                                   "feedback": Feedback.query.count(), "wrong": Feedback.query.filter_by(is_correct=False).count()},
                           feedback=Feedback.query.order_by(Feedback.id.desc()).limit(30).all(),
                           activity=Analysis.query.order_by(Analysis.id.desc()).limit(15).all())


@app.post("/admin/user/<int:id>/<action>")
@admin_required
def admin_user(id, action):
    u = db.get_or_404(User, id)
    if u.id == current_user.id:
        flash("You can't change your own account here.", "err")
    elif action == "toggle":
        u.active = not u.active
    elif action == "admin":
        u.is_admin = not u.is_admin
    elif action == "delete":
        Analysis.query.filter_by(user_id=u.id).delete()
        Notification.query.filter_by(user_id=u.id).delete()
        db.session.delete(u)
    db.session.commit()
    return redirect(url_for("admin"))


@app.route("/admin/ml")
@admin_required
def admin_ml():
    return render_template("admin_ml.html", datasets=Dataset.query.order_by(Dataset.id.desc()).all(),
                           runs=ModelRun.query.order_by(ModelRun.id.desc()).all())


@app.post("/admin/dataset")
@admin_required
def dataset_upload():
    f = request.files.get("file")
    if not f or not f.filename.lower().endswith(".csv"):
        flash("Choose a .csv file.", "err")
        return redirect(url_for("admin_ml"))
    try:
        raw = pd.read_csv(f, encoding="utf-8", encoding_errors="replace")
        df = ml.normalize_df(raw)
    except Exception as e:
        flash(f"Dataset rejected: {e}", "err")
        return redirect(url_for("admin_ml"))
    name = re.sub(r"[^\w.-]", "_", f.filename)
    path = os.path.join(DATA_DIR, f"{datetime.utcnow():%y%m%d%H%M%S}_{name}")
    df.to_csv(path, index=False)
    db.session.add(Dataset(name=name, path=path, rows=len(df), spam_rows=int(df.label.sum())))
    db.session.commit()
    flash(f"Dataset cleaned and saved: {len(raw)} rows in, {len(df)} usable rows out.", "ok")
    return redirect(url_for("admin_ml"))


@app.post("/admin/dataset/<int:id>/delete")
@admin_required
def dataset_delete(id):
    ds = db.get_or_404(Dataset, id)
    if os.path.exists(ds.path):
        os.remove(ds.path)
    db.session.delete(ds)
    db.session.commit()
    return redirect(url_for("admin_ml"))


@app.post("/admin/train")
@admin_required
def admin_train():
    ds = db.get_or_404(Dataset, request.form.get("dataset", type=int))
    algo = request.form.get("algo", "logistic_regression")
    df = pd.read_csv(ds.path)
    if request.form.get("feedback"):
        extra = [{"text": f"{f.analysis.subject} {f.analysis.body}", "label": int(f.correct_label == "Spam")}
                 for f in Feedback.query.filter_by(is_correct=False).all()]
        df = pd.concat([df, pd.DataFrame(extra)], ignore_index=True)
    try:
        run = train_run(ds.name + (" + feedback" if request.form.get("feedback") else ""), df, algo)
        flash(f"Model #{run.id} trained. Accuracy {run.m['accuracy']:.1%}. Activate it to use it.", "ok")
    except Exception as e:
        db.session.rollback()
        flash(f"Training failed: {e}", "err")
    return redirect(url_for("admin_ml"))


@app.post("/admin/model/<int:id>/activate")
@admin_required
def model_activate(id):
    activate_run(db.get_or_404(ModelRun, id))
    db.session.commit()
    return redirect(url_for("admin_ml"))


with app.app_context():
    bootstrap()

if __name__ == "__main__":
    app.run(debug=True)