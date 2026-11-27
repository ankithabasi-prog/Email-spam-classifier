"""Builds a small synthetic starter dataset so the app works on first run.
For real accuracy, upload a real dataset (e.g. Kaggle SMS Spam / Enron) from Admin > Datasets."""
import random
import pandas as pd

S_OPEN = ["Congratulations! You have won", "URGENT: Claim your", "Limited offer: get a free", "Final notice: verify your",
          "Act now to receive", "You are selected for a", "Dear customer, your account needs"]
S_MID = ["$1,000 cash prize", "free iPhone 15", "lottery of 5 million dollars", "bank account verification",
         "credit card bonus", "risk-free investment plan", "crypto giveaway", "cheap loan approval"]
S_END = ["Click here http://bit.ly/claim-{n} now!", "Visit http://secure-login-{n}.xyz/verify immediately.",
         "Reply with your password and bank details within 24 hours.", "Call now, guaranteed 100% no obligation!!!",
         "Unsubscribe or lose access. www.free-prizes{n}.top", "Open http://192.168.{n}.5/login to confirm."]
H_OPEN = ["Hi team,", "Hello,", "Hi Sara,", "Dear Professor,", "Good morning,", "Hi all,"]
H_MID = ["attaching the meeting notes from yesterday's project review", "can we move the standup to 10:30 tomorrow",
         "please find the invoice for last month's consulting work", "the quarterly report draft is ready for your feedback",
         "reminder that the lab session is rescheduled to Thursday", "thanks for the update on the deployment schedule",
         "here is the agenda for next week's planning call", "I pushed the fixes to the repository, please review"]
H_END = ["Let me know if that works.", "Thanks and regards, Ravi", "See you at the office.",
         "Please review when you get a chance.", "Best, Anita", "Details are in https://docs.company.com/plan/{n}."]


def make(n=400):
    random.seed(1)
    rows = []
    for _ in range(n):
        k = random.randint(10, 999)
        rows.append((f"{random.choice(S_OPEN)} {random.choice(S_MID)}. {random.choice(S_END).format(n=k)}", 1))
        rows.append((f"{random.choice(H_OPEN)} {random.choice(H_MID)}. {random.choice(H_END).format(n=k)}", 0))
    return pd.DataFrame(rows, columns=["text", "label"])