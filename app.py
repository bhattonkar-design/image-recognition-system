from flask import Flask, jsonify, render_template, request
from model_engine import ImageClassifier

app = Flask(__name__)
classifier = ImageClassifier()


@app.route("/")
def index():
  return render_template("index.html")


@app.route("/api/predict", methods=["POST"])
def predict():
  if "file" not in request.files:
    return jsonify({"status": "error", "message": "No file uploaded."}), 400

  file = request.files["file"]
  if file.filename == "":
    return jsonify({"status": "error", "message": "Empty file name."}), 400

  try:
    image_bytes = file.read()
    predictions = classifier.predict(image_bytes, top_k=5)
    return jsonify({
        "status": "success",
        "top_prediction": predictions[0],
        "predictions": predictions,
    })
  except Exception as e:
    return jsonify({"status": "error", "message": str(e)}), 500


if __name__ == "__main__":
  app.run(host="127.0.0.1", port=5000, debug=True)