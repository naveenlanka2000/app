from flask import Flask, render_template, request, redirect, url_for, flash
from flask_mail import Mail, Message
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np

# Define a mock users dictionary (email:password)
users = {
    'test@example.com': {'password': 'password123'}  # Example user
}

# Initialize the Flask app
app = Flask(__name__)

# Secret key for Flask sessions (needed for login system)
app.secret_key = 'your_secret_key'

# Flask-Mail configuration for sending emails
app.config['MAIL_SERVER'] = 'smtp.gmail.com'
app.config['MAIL_PORT'] = 465
app.config['MAIL_USERNAME'] = 'your_email@gmail.com'  # Replace with your Gmail
app.config['MAIL_PASSWORD'] = 'your_app_specific_password'  # Use the app-specific password
app.config['MAIL_USE_TLS'] = False
app.config['MAIL_USE_SSL'] = True
mail = Mail(app)

# Flask-Login setup
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'  # Redirect to login if not logged in

# Load your pre-trained machine learning model
model = tf.keras.models.load_model('model/medicineplant_model222.keras', compile=False)


# List of plant class labels (Add more plant names if needed)
class_labels = ['akkapana', 'iramusu', 'kaduru', 'yakinaran']

# Dictionaries
ayurvedic_info_dict = {
    "akkapana": [
        "Treats skin disorders", "Cooling agent", "Detoxifies body", "External paste for burns"
    ],
    "iramusu": [
        "Relieves joint pain", "Acts as a diuretic", "Reduces fever", "Strengthens immunity"
    ],
    "kaduru": [
        "Improves digestion", "Helps in detoxification", "Good for respiratory issues", "Used for muscle pain relief"
    ],
    "yakinaran": [
        "Relieves joint pain", "Improves skin health", "Acts as an anti-inflammatory", "Helps reduce stress"
    ]
}

plant_details = {
    "akkapana": {
        "scientific_name": "Kalanchoe pinnata",
        "origin": "Tropical regions (Sri Lanka, India)",
        "properties": [
            "Used for skin disorders and wounds",
            "Juice consumed for fever and cough",
            "Anti-inflammatory and antimicrobial effects",
            "Traditional external application for burns"
        ]
    },
    "iramusu": {
        "scientific_name": "Hemidesmus indicus",
        "origin": "South Asia (Sri Lanka, India)",
        "properties": [
            "Blood purifier and detoxifier",
            "Used for skin diseases and fever",
            "Antioxidant and anti-inflammatory",
            "Root used in herbal drinks like nannari"
        ]
    },
    "kaduru": {
        "scientific_name": "Pongamia pinnata",
        "origin": "South Asia (Sri Lanka, India)",
        "properties": [
            "Used in traditional medicine for digestive issues",
            "Oil from seeds applied for skin diseases",
            "Anti-inflammatory effects",
            "Bark decoction used for respiratory ailments"
        ]
    },
    "yakinaran": {
        "scientific_name": "Atalantia ceylanica",
        "origin": "Sri Lanka",
        "properties": [
            "Used to treat digestive ailments and fevers",
            "Leaves used in traditional remedies",
            "Antioxidant and antimicrobial effects",
            "Inhalation of boiled leaves for respiratory relief"
        ]
    }
}

preparation_remedies = {
    "akkapana": [
        "Crush leaves and apply paste on wounds/burns.",
        "Boil leaves for decoction to treat cough and cold."
    ],
    "iramusu": [
        "Roots boiled to make herbal tea for detoxification.",
        "Powder mixed with honey for skin disorders."
    ],
    "kaduru": [
        "Seed oil applied for skin conditions.",
        "Bark decoction used for fever and digestive problems."
    ],
    "yakinaran": [
        "Leaves boiled and inhaled for respiratory issues.",
        "Decoction used for stomach problems."
    ]
}

usage_remedies = {
    "akkapana": [
        "Used in Ayurvedic preparations for fever.",
        "Applied externally for skin healing."
    ],
    "iramusu": [
        "Used in beverages as a natural coolant.",
        "Given for joint pain and chronic ailments."
    ],
    "kaduru": [
        "Applied oil for eczema and skin disorders.",
        "Used cautiously in small doses for digestion."
    ],
    "yakinaran": [
        "Taken for stress relief and relaxation.",
        "Traditional use for improving skin health."
    ]
}

# Function to preprocess the image before making a prediction
def preprocess_image(file_path):
    img = image.load_img(file_path, target_size=(224, 224))  # Resize the image to 224x224
    img_array = image.img_to_array(img) / 255.0  # Convert image to array and normalize to [0,1]
    img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension
    return img_array

# Route to handle the contact form (POST and GET)
@app.route('/contact', methods=['GET', 'POST'])
def contact():
    if request.method == 'POST':  # When the form is submitted
        subject = request.form['subject']
        email = request.form['email']
        message = request.form['message']

        msg = Message(subject, sender=email, recipients=['your_email@gmail.com'])
        msg.body = message  # Set the message content
        try:
            mail.send(msg)  # Send the email
            return redirect(url_for('thank_you'))  # Redirect to thank you page
        except Exception as e:
            return f"Email sending failed: {str(e)}"
    return render_template('contact.html')  # Render the contact form page

# Route for the thank you page after submitting the contact form
@app.route('/thank-you')
def thank_you():
    return render_template('thank_you.html')  # Simple thank you message after form submission

# Index page route (home page)
@app.route('/')
def index():
    return render_template('index.html')  # Render the home page (index.html)

# Prediction route for leaf classification
@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return redirect(request.url)
    file = request.files['file']
    
    if file:
        # Save the uploaded image temporarily
        file_path = 'static/images/' + file.filename
        file.save(file_path)
        
        # Preprocess the image and make a prediction
        img_array = preprocess_image(file_path)
        preds = model.predict(img_array)  # Make a prediction
        predicted_index = np.argmax(preds)
        predicted_class = class_labels[predicted_index]  # Get the predicted class (plant name)
        confidence = float(np.max(preds))  # Get the confidence level

        ayurvedic_info = ayurvedic_info_dict.get(predicted_class, [])
    plant_info = plant_details.get(predicted_class, {})
    prep_info = preparation_remedies.get(predicted_class, [])
    usage_info = usage_remedies.get(predicted_class, [])

    return render_template(
        'result.html',
        predicted_class=predicted_class,
        confidence=confidence,
        file_path=file_path,
        ayurvedic_info=ayurvedic_info,
        plant_info=plant_info,
        preparation_info=prep_info,
        usage_info=usage_info
    )

# User class for Flask-Login
class User(UserMixin):
    def __init__(self, email):
        self.id = email

    def get_id(self):
        return self.id

# User loader function for Flask-Login
@login_manager.user_loader
def load_user(user_id):
    return User(user_id) if user_id in users else None

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        email = request.form['email']
        password = request.form['password']

        # Check if email already exists
        if email in users:
            flash('Email already exists', 'error')
        else:
            # Add new user to the dictionary
            users[email] = {'password': password}
            flash('Signup successful! You can now login.', 'success')
            return redirect(url_for('login'))  # Redirect to login page after successful signup

    return render_template('signup.html')  # Render signup page

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form['email']
        password = request.form['password']

        # Validate the user credentials
        if email in users and users[email]['password'] == password:
            user = User(email)  # Create a User object with the email
            login_user(user)  # Log the user in
            return redirect(url_for('home'))  # Redirect to home page after login
        else:
            flash('Invalid email or password', 'error')

    return render_template('login.html')  # Render login page

@app.route('/submit_feedback', methods=['POST'])
@login_required  # If you want users to be logged in
def submit_feedback():
    name = request.form['name']
    email = request.form['email']
    message = request.form['message']

    # Here, you can save the feedback to a database or send an email
    print(f"Feedback from {name} ({email}): {message}")

    flash('Thank you for your feedback!', 'success')
    return redirect(url_for('contact'))


@app.route('/home')
@login_required
def home():
    return f'Welcome, {current_user.id}!'  # Display logged-in user's email

@app.route('/logout')
@login_required
def logout():
    logout_user()  # Log out the current user
    return redirect(url_for('login'))  # Redirect to login page after logout

@app.route('/dashboard')
@login_required  # Optional: Ensure the user is logged in
def dashboard():
    return render_template('dashboard.html')  # Render the dashboard page


if __name__ == '__main__':
    app.run(debug=True)  # Run the app in debug mode
