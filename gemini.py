import os
from flask import Flask, render_template, request
import google.generativeai as genai
from app import app # Assuming 'app' is the Flask instance from app.py

# Configure the Gemini API key
genai.configure(api_key=os.environ.get("AERIAL_Gemini_API_Key"))

# Set a default response to display on initial page load
default_response = "The machine is idle. Enter a question below."

# The single route for both page display and form submission
@app.route('/', methods=['GET', 'POST'])
def home():
    if request.method == 'POST':
        user_input = request.form.get('user_input')

        if not user_input:
            # Handle empty input gracefully
            response_text = "Please enter a question."
        else:
            try:
                # Call Gemini API with the user's input
                model = genai.GenerativeModel('gemini-2.5-flash')
                gemini_response = model.generate_content(user_input)
                response_text = gemini_response.text
            except Exception as e:
                response_text = f"An error occurred: {e}"
        
        # Render the template with the new response
        return render_template('layout.html', data=response_text)
    
    # This runs for the initial GET request
    return render_template('layout.html', data=default_response)