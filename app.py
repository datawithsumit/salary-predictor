import numpy as np
from flask import Flask, request, render_template
import pickle

application = Flask(__name__)  # Initialize the Flask App
model = pickle.load(open('model.pkl', 'rb'))

# Store last 5 predictions
history = []

@application.route('/')
def home():
    return render_template('index.html', history=history)

@application.route('/predict', methods=['POST'])
def predict():
    try:
        experience = int(request.form['experience'])
        test_score = int(request.form['test_score'])
        interview_score = int(request.form['interview_score'])
        skill_level = int(request.form['skill_level'])
    except:
        return render_template('index.html',
                               prediction_text="Invalid input! Please enter valid numbers.",
                               history=history)

    # Validation
    if experience < 0:
        return render_template('index.html',
                               prediction_text="Experience cannot be negative.",
                               history=history)

    if test_score < 0 or test_score > 10:
        return render_template('index.html',
                               prediction_text="Test score must be between 0 and 10.",
                               history=history)

    if interview_score < 0 or interview_score > 10:
        return render_template('index.html',
                               prediction_text="Interview score must be between 0 and 10.",
                               history=history)

    if skill_level < 1 or skill_level > 3:
        return render_template('index.html',
                               prediction_text="Invalid skill level.",
                               history=history)

    # Model prediction
    final_features = [np.array([experience, test_score, interview_score, skill_level])]
    prediction = model.predict(final_features)

    output = round(prediction[0], 2)

    # Apply salary bounds
    if output < 300000:
        output = 300000
    elif output > 3000000:
        output = 3000000

    output_inr = int(output)

    # Store prediction in history
    history.append({
        "exp": experience,
        "test": test_score,
        "interview": interview_score,
        "skill": skill_level,
        "salary": output_inr
    })

    # Keep only last 5 predictions
    if len(history) > 5:
        history.pop(0)

    # Calculate salary range
    lower = int(output_inr * 0.9)
    upper = int(output_inr * 1.1)

    return render_template(
        'index.html',
        prediction_text='Predicted Salary Range: ₹ {:,} - ₹ {:,}'.format(lower, upper),
        history=history
    )

if __name__ == "__main__":
    application.run(debug=True)