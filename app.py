from flask import Flask, render_template, request
from backend.summarizer import extract_summary  # import your summarizer function

app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def index():
    summary = ""
    if request.method == "POST":
        text = request.form["input_text"]
        top_n = int(request.form["top_n"])
        summary = extract_summary(text, top_n=top_n)
    return render_template("index.html", summary=summary)

if __name__ == "__main__":
    app.run(debug=True)
