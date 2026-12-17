import os
import pickle
import matplotlib.pyplot as plt
from flask import Flask, render_template, request, redirect, url_for, session, flash
from werkzeug.utils import secure_filename
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import pandas as pd

app = Flask(__name__)
app.secret_key = 'your_secret_key'

UPLOAD_FOLDER = 'uploads/'
ALLOWED_EXTENSIONS = {'csv'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

model = None
vectorizer = None

# Ensure upload folder exists
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/')
def home():
    return redirect(url_for('login'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        if username == 'admin' and password == 'admin':
            session['logged_in'] = True
            return redirect(url_for('upload'))
        else:
            flash('Invalid credentials', 'error')
    return render_template('login.html')

@app.route('/upload', methods=['GET', 'POST'])
def upload():
    global model, vectorizer
    if not session.get('logged_in'):
        return redirect(url_for('login'))

    accuracy = None
    success_message = None
    if request.method == 'POST':
        file = request.files['dataset']
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)

            df = pd.read_csv(filepath)
            X_train, X_test, y_train, y_test = train_test_split(df['text'], df['label'], test_size=0.2, random_state=42)

            vectorizer = CountVectorizer(stop_words='english')
            X_train_vectorized = vectorizer.fit_transform(X_train)
            X_test_vectorized = vectorizer.transform(X_test)

            model = RandomForestClassifier()
            model.fit(X_train_vectorized, y_train)

            y_pred = model.predict(X_test_vectorized)
            accuracy = accuracy_score(y_test, y_pred) * 100

            # Save Model & Vectorizer
            pickle.dump(model, open('model.pkl', 'wb'))
            pickle.dump(vectorizer, open('vectorizer.pkl', 'wb'))

            # Generate Accuracy Graph
            plt.figure(figsize=(6, 4))
            plt.bar(["Model Accuracy"], [accuracy], color=['green'])
            plt.ylabel("Accuracy (%)")
            plt.title("Spam Detection Model Performance")
            plt.savefig("static/images/accuracy.png")

            # Set success message
            success_message = f'Dataset uploaded and model trained successfully! Accuracy: {accuracy:.2f}%'

            return redirect(url_for('predict', success_message=success_message, accuracy=accuracy))

    return render_template('upload.html', accuracy=accuracy, success_message=success_message)

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    global model, vectorizer

    if model is None or vectorizer is None:
        try:
            model = pickle.load(open('model.pkl', 'rb'))
            vectorizer = pickle.load(open('vectorizer.pkl', 'rb'))
        except FileNotFoundError:
            flash("Model not trained. Please upload a dataset first.", 'error')
            return redirect(url_for('upload'))

    prediction = None
    if request.method == 'POST':
        message = request.form['message']
        message_vector = vectorizer.transform([message])
        prediction = "Spam" if model.predict(message_vector)[0] == 1 else "Ham"

    return render_template('predict.html', prediction=prediction)

@app.route('/accuracy')
def accuracy_page():
    if model is None or vectorizer is None:
        flash("Model not trained. Please upload a dataset first.", 'error')
        return redirect(url_for('upload'))
    
    # Assuming accuracy image is generated and stored as 'accuracy.png'
    accuracy_image_path = 'static/images/accuracy.png'
    
    return render_template('accuracy.html', accuracy_image=accuracy_image_path)

@app.route('/logout')
def logout():
    session.pop('logged_in', None)
    flash("Logged out successfully.", 'success')
    return redirect(url_for('login'))

if __name__ == '__main__':
    app.run(debug=True)
