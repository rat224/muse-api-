from flask import Flask, request, jsonify
import tensorflow_hub as hub
import numpy as np

# Load mUSE model
print("Loading mUSE model...")
model = hub.load("https://tfhub.dev/google/universal-sentence-encoder-multilingual/3")
print("Model loaded!")

app = Flask(__name__)

@app.route("/compare", methods=["POST"])
def compare_text():
    try:
        data = request.get_json()
        text1 = data.get("text1", "")
        text2 = data.get("text2", "")

        if not text1 or not text2:
            return jsonify({"error": "Both text1 and text2 are required"}), 400

        embeddings = model([text1, text2])
        similarity = np.inner(embeddings[0], embeddings[1])[0]

        return jsonify({
            "text1": text1,
            "text2": text2,
            "similarity": float(similarity)
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/", methods=["GET"])
def home():
    return "mUSE API is running!"

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
