from flask import (
    Flask,
    render_template,
    request,
    redirect,
    session
)

import os
import joblib
import pandas as pd
import chromadb
import ollama
import sqlite3
from sentence_transformers import SentenceTransformer

# ==================================================
# FLASK
# ==================================================

app = Flask(__name__)
app.secret_key = "loan-rag-secret-key"

# ==================================================
# ADMIN LOGIN
# ==================================================

ADMIN_USERNAME = "admin"
ADMIN_PASSWORD = "bank123"

# ==================================================
# FOLDERS
# ==================================================

UPLOAD_FOLDER = "uploads"
KYC_FOLDER = "uploads/kyc"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(KYC_FOLDER, exist_ok=True)

# ==================================================
# LOAD MODEL
# ==================================================

loan_model = joblib.load("loan_model_v2.pkl")
encoders = joblib.load("encoders_v2.pkl")

# ==================================================
# CHROMADB
# ==================================================

client = chromadb.PersistentClient(
    path="chroma_db"
)

collection = client.get_collection(
    "bank_policies"
)

# ==================================================
# EMBEDDING MODEL
# ==================================================

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)
@app.route("/version")
def version():
    return "APP VERSION 123"
# ==================================================
# HOME
# ==================================================

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/test")
def test():
    return "TEST WORKS"
# ==================================================
# USER PAGE
# ==================================================

@app.route("/user")
def user():
    return render_template("user.html")

# ==================================================
# CHATBOT PAGE
# ==================================================

@app.route("/chatbot")
def chatbot():
    return render_template("chatbot.html")

# ==================================================
# CHATBOT ANSWER
# ==================================================

@app.route("/ask", methods=["POST"])
def ask():

    question = request.form["question"]

    query_embedding = embedding_model.encode(
        question
    )

    results = collection.query(
        query_embeddings=[
            query_embedding.tolist()
        ],
        n_results=2
    )

    docs = "\n\n".join(
        results["documents"][0]
    )

    prompt = f"""
You are a banking loan assistant.

Answer only from the provided context.

Context:
{docs}

Question:
{question}
"""

    response = ollama.chat(
        model="llama3.2:1b",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    answer = response["message"]["content"]

    return render_template(
        "chatbot.html",
        answer=answer
    )

# ==================================================
# ADMIN LOGIN
# ==================================================

@app.route(
    "/admin/login",
    methods=["GET", "POST"]
)
def admin_login():

    if request.method == "POST":

        username = request.form["username"]
        password = request.form["password"]

        if (
            username == ADMIN_USERNAME
            and password == ADMIN_PASSWORD
        ):

            session["admin"] = True

            return redirect("/admin")

        return "Invalid Username or Password"

    return render_template(
        "admin_login.html"
    )

# ==================================================
# LOGOUT
# ==================================================

@app.route("/logout")
def logout():

    session.clear()

    return redirect("/")

# ==================================================
# ADMIN DASHBOARD
# ==================================================

@app.route("/admin")
def admin():

    if not session.get("admin"):
        return redirect("/admin/login")

    return render_template("admin.html")

# ==================================================
# POLICY UPLOAD
# ==================================================

@app.route(
    "/upload_policy",
    methods=["POST"]
)
def upload_policy():

    if not session.get("admin"):
        return redirect("/admin/login")

    file = request.files["policy_file"]

    filepath = os.path.join(
        UPLOAD_FOLDER,
        file.filename
    )

    file.save(filepath)

    updates = pd.read_csv(filepath)

    for _, row in updates.iterrows():

        title = row["Title"]

        data = collection.get()

        ids_to_delete = []

        for i, metadata in enumerate(
            data["metadatas"]
        ):

            if (
                metadata
                and metadata.get("title")
                == title
            ):
                ids_to_delete.append(
                    data["ids"][i]
                )

        if ids_to_delete:
            collection.delete(
                ids=ids_to_delete
            )

        doc = f"""
Section: {row['Section']}
Title: {row['Title']}
Policy: {row['Policy_Text']}
"""

        embedding = embedding_model.encode(
            doc
        )

        collection.add(
            ids=[
                str(row["Policy_ID"])
            ],
            documents=[doc],
            embeddings=[
                embedding.tolist()
            ],
            metadatas=[
                {
                    "title":
                    row["Title"],

                    "section":
                    row["Section"]
                }
            ]
        )

    return """
    <h2>Knowledge Base Updated Successfully!</h2>
    <a href='/admin'>Back to Admin Dashboard</a>
    """

# ==================================================
# LOAN PREDICTION
# ==================================================

@app.route("/predict", methods=["POST"])
def predict():

    # =====================
    # KYC FILES
    # =====================
    name = request.form["name"]
    email = request.form["email"]
    phone = request.form["phone"]
    identity_file = request.files["identity_proof"]
    pan_file = request.files["pan_card"]
    income_file = request.files["income_certificate"]

    identity_file.save(
        os.path.join(KYC_FOLDER, identity_file.filename)
    )

    pan_file.save(
        os.path.join(KYC_FOLDER, pan_file.filename)
    )

    income_file.save(
        os.path.join(KYC_FOLDER, income_file.filename)
    )

    # =====================
    # USER DATA
    # =====================

    phone = request.form["phone"]

    age = int(request.form["age"])
    income = int(request.form["income"])
    home = request.form["home"]
    emp_length = float(request.form["emp_length"])
    intent = request.form["intent"]
    loan_amount = float(request.form["loan_amount"])
    default_file = request.form["default_file"]
    credit_history = float(
        request.form["credit_history"]
    )

    # =====================
    # DATAFRAME
    # =====================

    df = pd.DataFrame({
        "person_age": [age],
        "person_income": [income],
        "person_home_ownership": [home],
        "person_emp_length": [emp_length],
        "loan_intent": [intent],
        "loan_amnt": [loan_amount],
        "cb_person_default_on_file": [default_file],
        "cb_person_cred_hist_length": [credit_history]
    })

    # =====================
    # ENCODE
    # =====================

    for col in encoders:
        df[col] = encoders[col].transform(df[col])

    # =====================
    # PREDICT
    # =====================

    prediction = loan_model.predict(df)[0]

    result = (
        "Approved"
        if prediction == 0
        else "Rejected"
    )

    # =====================
    # SAVE APPLICATION
    # =====================

    application = pd.DataFrame([{
        "phone": phone,
        "age": age,
        "income": income,
        "home_ownership": home,
        "employment_length": emp_length,
        "loan_intent": intent,
        "loan_amount": loan_amount,
        "default_history": default_file,
        "credit_history": credit_history,
        "identity_proof": identity_file.filename,
        "pan_card": pan_file.filename,
        "income_certificate": income_file.filename,
        "prediction": result
    }])

    application.to_csv(
        "loan_applications.csv",
        mode="a",
        header=not os.path.exists(
            "loan_applications.csv"
        ),
        index=False
    )

    # =====================
    # KYC STATUS
    # =====================

    kyc_status = "Verified"

    # =====================
    # RAG EXPLANATION
    # =====================

    query = "loan approval policy"

    query_embedding = embedding_model.encode(
        query
    )

    results = collection.query(
        query_embeddings=[
            query_embedding.tolist()
        ],
        n_results=3
    )

    docs = "\n\n".join(
        results["documents"][0]
    )

    prompt = f"""
You are a banking loan analyst.

Loan Decision:
{result}

Income:
{income}

Loan Amount:
{loan_amount}

KYC Status:
{kyc_status}

Policies:
{docs}

Give a short explanation.
"""

    response = ollama.chat(
        model="llama3.2:1b",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    explanation = response["message"]["content"]

    return render_template(
    "result.html",
    prediction=result,
    kyc_status=kyc_status,
    explanation=explanation,
    phone=phone,
    name=name,
    email=email
)

@app.route("/applications")
def applications():

    if not session.get("admin"):
        return redirect("/admin/login")

    if not os.path.exists("loan_applications.csv"):
        return "No applications found."

    df = pd.read_csv("loan_applications.csv")

    total = len(df)

    approved = len(
        df[df["prediction"] == "Approved"]
    )

    rejected = len(
        df[df["prediction"] == "Rejected"]
    )

    approval_rate = round(
        (approved / total) * 100,
        2
    ) if total > 0 else 0

    return render_template(
        "applications.html",
        total=total,
        approved=approved,
        rejected=rejected,
        approval_rate=approval_rate,
        tables=[
            df.to_html(
                classes="table",
                index=False
            )
        ]
    )
    
@app.route("/analytics")
def analytics():

    if not session.get("admin"):
        return redirect("/admin/login")

    if not os.path.exists("loan_applications.csv"):
        return render_template(
            "analytics.html",
            total=0,
            approved=0,
            rejected=0,
            approval_rate=0
        )

    df = pd.read_csv("loan_applications.csv")

    total = len(df)

    approved = len(
        df[df["prediction"] == "Approved"]
    )

    rejected = len(
        df[df["prediction"] == "Rejected"]
    )

    approval_rate = round(
        (approved / total) * 100,
        2
    ) if total > 0 else 0

    return render_template(
        "analytics.html",
        total=total,
        approved=approved,
        rejected=rejected,
        approval_rate=approval_rate
    )

for rule in app.url_map.iter_rules():
    print(rule)       
if __name__ == "__main__":
    app.run(
        debug=True,
        use_reloader=False
    )  