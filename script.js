const emailForm = document.getElementById("emailForm");

const subjectInput = document.getElementById("subject");
const messageInput = document.getElementById("emailMessage");

const resultBox = document.getElementById("result");

const historyTable = document.getElementById("historyTable");
const searchInput = document.getElementById("searchInput");
const filterSelect = document.getElementById("filterSelect");

let emailHistory = [
    {
        subject: "Your monthly account statement",
        status: "legit",
        confidence: 98,
        date: "Today"
    },
    {
        subject: "You have won a free gift card",
        status: "spam",
        confidence: 99,
        date: "Today"
    },
    {
        subject: "Meeting notes - project update",
        status: "legit",
        confidence: 96,
        date: "Yesterday"
    },
    {
        subject: "Urgent: Verify your account",
        status: "spam",
        confidence: 94,
        date: "Yesterday"
    }
];

// Demo spam detection
function classifyEmail(text) {

    const spamWords = [
        "win",
        "winner",
        "won",
        "prize",
        "free money",
        "claim now",
        "urgent",
        "click here",
        "limited time",
        "verify your account",
        "lottery",
        "congratulations",
        "act now"
    ];

    let detectedWords = [];

    spamWords.forEach(word => {

        if (text.toLowerCase().includes(word)) {
            detectedWords.push(word);
        }

    });

    const containsLink = /https?:\/\/\S+/i.test(text);

    let spamScore = 20;

    spamScore += detectedWords.length * 15;

    if (containsLink) {
        spamScore += 10;
    }

    spamScore = Math.min(spamScore, 98);

    const isSpam = spamScore >= 50;

    return {
        isSpam: isSpam,
        confidence: isSpam ? spamScore : 100 - spamScore,
        detectedWords: detectedWords,
        containsLink: containsLink
    };
}

// Analyze email
emailForm.addEventListener("submit", function(event) {

    event.preventDefault();

    const subject = subjectInput.value.trim() || "Untitled Email";

    const message = messageInput.value.trim();

    if (message === "") {
        alert("Please enter an email message.");
        return;
    }

    const fullText = subject + " " + message;

    const prediction = classifyEmail(fullText);

    const status = prediction.isSpam ? "spam" : "legit";

    displayResult(prediction);

    addToHistory({
        subject: subject,
        status: status,
        confidence: prediction.confidence,
        date: "Just now"
    });

    updateStatistics();

});

// Display result
function displayResult(prediction) {

    resultBox.classList.remove("hidden");

    if (prediction.isSpam) {

        resultBox.innerHTML = `
            <h3 class="danger">
                ⚠ Spam Detected
            </h3>

            <p>
                This email appears to contain suspicious content.
            </p>

            <p>
                Confidence:
                <strong>${prediction.confidence}%</strong>
            </p>

            <div class="confidence-bar">
                <div
                    class="confidence-fill"
                    style="width: ${prediction.confidence}%"
                ></div>
            </div>

            <p>
                Suspicious keywords:
                ${prediction.detectedWords.length
                    ? prediction.detectedWords.join(", ")
                    : "No common keywords detected"}
            </p>

            <p>
                Demo prediction only. Connect your trained ML model
                for actual classification.
            </p>
        `;

    } else {

        resultBox.innerHTML = `
            <h3 class="success">
                ✓ Not Spam
            </h3>

            <p>
                This email appears to be legitimate.
            </p>

            <p>
                Confidence:
                <strong>${prediction.confidence}%</strong>
            </p>

            <div class="confidence-bar">
                <div
                    class="confidence-fill"
                    style="width: ${prediction.confidence}%"
                ></div>
            </div>

            <p>
                Demo prediction only. Connect your trained ML model
                for actual classification.
            </p>
        `;

    }

}

// Add email to history
function addToHistory(email) {

    emailHistory.unshift(email);

    renderHistory();

}

// Render history table
function renderHistory() {

    const searchText = searchInput.value.toLowerCase();

    const selectedFilter = filterSelect.value;

    const filteredEmails = emailHistory.filter(email => {

        const matchesSearch =
            email.subject.toLowerCase().includes(searchText);

        const matchesFilter =
            selectedFilter === "all" ||
            email.status === selectedFilter;

        return matchesSearch && matchesFilter;

    });

    historyTable.innerHTML = "";

    document.getElementById("emptyMessage")
        .classList.toggle("hidden", filteredEmails.length > 0);

    filteredEmails.forEach(email => {

        const row = document.createElement("tr");

        row.innerHTML = `
            <td>${escapeHTML(email.subject)}</td>

            <td>
                <span class="badge ${email.status}">
                    ${email.status === "spam"
                        ? "Spam"
                        : "Not Spam"}
                </span>
            </td>

            <td>${email.confidence}%</td>

            <td>${escapeHTML(email.date)}</td>
        `;

        historyTable.appendChild(row);

    });

}

// Prevent HTML injection in history text
function escapeHTML(text) {

    return String(text).replace(/[&<>"']/g, character => {

        const characters = {
            "&": "&amp;",
            "<": "&lt;",
            ">": "&gt;",
            '"': "&quot;",
            "'": "&#39;"
        };

        return characters[character];

    });

}

// Update dashboard statistics
function updateStatistics() {

    document.getElementById("totalCount").textContent =
        emailHistory.length;

    const spamCount = emailHistory.filter(
        email => email.status === "spam"
    ).length;

    const legitCount = emailHistory.filter(
        email => email.status === "legit"
    ).length;

    document.getElementById("spamCount").textContent =
        spamCount;

    document.getElementById("legitCount").textContent =
        legitCount;

}

// Search history
searchInput.addEventListener("input", renderHistory);

// Filter history
filterSelect.addEventListener("change", renderHistory);

// Clear form
document.getElementById("clearButton")
    .addEventListener("click", function() {

        emailForm.reset();

        resultBox.classList.add("hidden");

    });

// New analysis button
document.getElementById("newAnalysis")
    .addEventListener("click", function() {

        document.getElementById("analyzer")
            .scrollIntoView({
                behavior: "smooth"
            });

        messageInput.focus();

    });

// Light and dark theme
document.getElementById("themeButton")
    .addEventListener("click", function() {

        document.body.classList.toggle("dark");

        this.textContent =
            document.body.classList.contains("dark")
                ? "☀"
                : "☾";

    });

// Initial page rendering
renderHistory();

updateStatistics();