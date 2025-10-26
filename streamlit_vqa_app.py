import streamlit as st
import os
from io import BytesIO
from google import genai
from google.genai.errors import APIError
from PIL import Image

# --- Configuration ---
MODEL_NAME = "gemini-2.5-flash"

st.set_page_config(
    page_title="Gemini Visual Q&A",
    page_icon="✨",
    layout="centered"
)

# --- Core Logic Function ---

def get_gemini_response(api_key, prompt, uploaded_file):
    """
    Connects to the Gemini API and generates content based on the prompt and image.
    """
    if not api_key:
        st.error("Please enter your Gemini API Key in the sidebar.")
        return None

    try:
        # 1. Initialize the client
        client = genai.Client(api_key=api_key)

        # 2. Read and convert the image file to PIL Image
        image_bytes = uploaded_file.read()
        image = Image.open(BytesIO(image_bytes))

        # 3. Construct the contents array (Image + Text)
        contents = [prompt, image]

        # 4. Generate content
        st.info(f"Sending request to {MODEL_NAME}...")
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=contents
        )

        return response.text

    except APIError as e:
        st.error(f"Gemini API Error: {e}")
        return None
    except Exception as e:
        st.error(f"An unexpected error occurred: {e}")
        return None

# --- Streamlit UI ---

st.title("✨ Gemini Visual Question Answering")
st.markdown("Upload an image and ask any question about it using the multimodal capabilities of the Gemini model.")

# 1. API Key Input (Sidebar)
st.sidebar.header("Configuration")
api_key = st.sidebar.text_input(
    "Gemini API Key",
    type="password",
    help="Get your key from Google AI Studio. This is required for the application to work."
)

# 2. File Uploader
uploaded_file = st.file_uploader(
    "Upload an Image",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=False,
    help="Only JPG, JPEG, and PNG files are accepted."
)

if uploaded_file is not None:
    # Display the uploaded image
    st.image(uploaded_file, caption='Uploaded Image', use_column_width=True)

# 3. Text Prompt
input_prompt = st.text_input(
    "Ask a question about the image:",
    placeholder="e.g., What color is the main object, and what might it be used for?",
    key="prompt_input"
)

# 4. Submission Button
if st.button("Analyze Image", use_container_width=True, type="primary"):
    if uploaded_file and input_prompt and api_key:
        # Show status and clear response area
        st.session_state['response'] = None
        with st.spinner('Waiting for Gemini to analyze...'):
            # Call the core logic
            response_text = get_gemini_response(api_key, input_prompt, uploaded_file)
            st.session_state['response'] = response_text
    elif not api_key:
        st.error("Please ensure your Gemini API Key is entered in the sidebar.")
    elif not uploaded_file:
        st.error("Please upload an image before analyzing.")
    elif not input_prompt:
        st.error("Please enter a question about the image.")

# 5. Response Display
if 'response' in st.session_state and st.session_state['response']:
    st.header("Gemini's Response")
    st.markdown(st.session_state['response'])

st.sidebar.markdown("""
---
**Model Used:** `gemini-2.5-flash`
""")
