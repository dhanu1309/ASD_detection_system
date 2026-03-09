from flask import Flask, render_template, request, session, redirect, url_for
import pickle

app = Flask(__name__)
app.secret_key = "asd_secret_key"

# Load trained ML model
model = pickle.load(open("ASD_model.sav", "rb"))


# ---------------- HOME ----------------

@app.route("/")
def home():
    session.clear()
    return render_template("index.html")


# ---------------- PATIENT DETAILS ----------------

@app.route("/details", methods=["GET", "POST"])
def details():

    if request.method == "POST":

        session["patient"] = {
            "name": request.form.get("name"),
            "Age": int(request.form.get("age")),
            "Sex": 1 if request.form.get("gender") == "Male" else 0,
            "Family_mem_with_ASD": 1 if request.form.get("family") == "Yes" else 0
        }

        return redirect(url_for("general_test1"))

    return render_template("patient_details.html")


# ---------------- GENERAL TEST 1 ----------------

@app.route("/general_test1", methods=["GET", "POST"])
def general_test1():

    if request.method == "POST":

        session["general1"] = {
            "Qchat_10_Score": int(request.form.get("Qchat_10_Score")),
            "Speech_Delay": int(request.form.get("Speech_Delay")),
            "Learning_disorder": int(request.form.get("Learning_disorder")),
            "Genetic_Disorders": int(request.form.get("Genetic_Disorders")),
            "Depression": int(request.form.get("Depression"))
        }

        return redirect(url_for("general_test2"))

    return render_template("general_test1.html")


# ---------------- GENERAL TEST 2 ----------------

@app.route("/general_test2", methods=["GET", "POST"])
def general_test2():

    if request.method == "POST":

        session["general2"] = {
            "Global_developoental_delay": int(request.form.get("Global_developoental_delay")),
            "SocialORBehavioural_Issues": int(request.form.get("SocialORBehavioural_Issues")),
            "Childhood_Autism_Rating_Scale": int(request.form.get("Childhood_Autism_Rating_Scale")),
            "Anxiety_disorder": int(request.form.get("Anxiety_disorder")),
            "Social_Responsiveness_Scale": int(request.form.get("Social_Responsiveness_Scale"))
        }

        return redirect(url_for("week1"))

    return render_template("general_test2.html")


# ---------------- WEEK 1 ----------------

@app.route("/week1", methods=["GET", "POST"])
def week1():

    if request.method == "POST":

        session["week1"] = [
            int(request.form.get(f"w1_{i}")) for i in range(1, 6)
        ]

        return redirect(url_for("week2"))

    return render_template("week1.html", progress=25)


# ---------------- WEEK 2 ----------------

@app.route("/week2", methods=["GET", "POST"])
def week2():

    if request.method == "POST":

        session["week2"] = [
            int(request.form.get(f"w2_{i}")) for i in range(1, 6)
        ]

        return redirect(url_for("week3"))

    return render_template("week2.html", progress=50)


# ---------------- WEEK 3 ----------------

@app.route("/week3", methods=["GET", "POST"])
def week3():

    if request.method == "POST":

        session["week3"] = [
            int(request.form.get(f"w3_{i}")) for i in range(1, 6)
        ]

        return redirect(url_for("week4"))

    return render_template("week3.html", progress=75)


# ---------------- WEEK 4 ----------------

@app.route("/week4", methods=["GET", "POST"])
def week4():

    # Safety check
    if "week1" not in session:
        return redirect(url_for("home"))

    if request.method == "POST":

        week1 = session["week1"]
        week2 = session["week2"]
        week3 = session["week3"]

        general1 = session["general1"]
        general2 = session["general2"]

        p = session["patient"]

        w4 = [
            int(request.form.get(f"w4_{i}")) for i in range(1, 6)
        ]

        # Feature vector (must match dataset structure)
        features = week1 + week2 + [
            general2["Social_Responsiveness_Scale"],
            p["Age"],
            general1["Qchat_10_Score"],
            general1["Speech_Delay"],
            general1["Learning_disorder"],
            general1["Genetic_Disorders"],
            general1["Depression"],
            general2["Global_developoental_delay"],
            general2["SocialORBehavioural_Issues"],
            general2["Childhood_Autism_Rating_Scale"],
            general2["Anxiety_disorder"],
            p["Sex"],
            w4[4],  # Jaundice proxy
            p["Family_mem_with_ASD"]
        ]

        # ML Prediction
        prediction = model.predict([features])[0]

        # Calculate total screening score
        total_score = sum(week1) + sum(week2) + sum(week3) + sum(w4)

        # Risk classification
        if total_score <= 10:
            risk = "Low"
        elif total_score <= 15:
            risk = "Moderate"
        else:
            risk = "High"

        # Final Result Logic
        if prediction == 1 and risk == "High":

            result = "POSITIVE"

            recommendation = """
            Strong indicators of Autism Spectrum Disorder detected.
            Please consult a developmental pediatrician or child
            psychologist for a detailed clinical evaluation.
            """

        elif prediction == 1 and risk == "Moderate":

            result = "NEUTRAL"

            recommendation = """
            Some behavioural indicators were observed.
            It is recommended to monitor the child's development
            and consult a healthcare professional if symptoms persist.
            """

        else:

            result = "NEGATIVE"

            recommendation = """
            Behaviour appears typical based on the screening results.
            Continue supporting healthy development and consult a
            professional if concerns arise.
            """

        return render_template(
            "result.html",
            score=total_score,
            risk=risk,
            res=result,
            rec=recommendation
        )

    return render_template("week4.html", progress=100)


# ---------------- RUN APP ----------------

if __name__ == "__main__":
    app.run(debug=True)