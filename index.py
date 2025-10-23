from flask import Flask, jsonify, request
from vectorizer import ImageVectorizer

app = Flask(__name__)


@app.route('/vectorize', methods=['POST'])
def vectorize_image():
    image_data = request.data
    vectorizer = ImageVectorizer()
    vector = vectorizer.vectorize(image_data)
    return jsonify({'vector': vector.tolist()})


if __name__ == '__main__':
    app.run()
