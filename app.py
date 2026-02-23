from flask import *
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load data
data = pd.read_csv("conv.csv")

app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def home():
    chat_history = ""
    status_msg = "System Online"

    if request.method == "POST":
        old_chat = request.form.get("chat", "").strip()
        qts = request.form.get("qts", "").strip()
        
        if qts:
            questions = data["question"].fillna("").str.lower().tolist()
            texts = [qts.lower()] + questions
            cv = CountVectorizer()
            vector = cv.fit_transform(texts)
            cs = cosine_similarity(vector)
            score = cs[0][1:]
            
            data["score"] = score * 100
            result = data.sort_values(by="score", ascending=False)
            result = result[result.score > 15]

            if len(result) == 0:
                ans_text = "Chitty: Sorry, Please look into my LinkedIn Profile"
            else: 
                ans_text = "Chitty: " + str(result.head(1)["answer"].values[0])

            new_exchange = f"User: {qts}\n{ans_text}"
            chat_history = f"{old_chat}\n\n{new_exchange}".strip()
            status_msg = "Response Generated"
        else:
            chat_history = old_chat

    return render_template("home.html", chat=chat_history, msg=status_msg)

#if __name__ == "__main__":
    #app.run(debug=True, reloader=True)