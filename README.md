# ribot_college_chatbot
NLP College enquiry chatbot using NLTK, Keras, Tkinter.
# Ribot – College Assistant Chatbot

An NLP-based chatbot that answers common college enquiries (admissions, fees, courses, placements, hostel and more). It uses **NLTK** for text processing and a **Keras neural network** for intent classification, with a chat-style **Tkinter** interface.

## Features
- Understands student questions across **93 intents**, trained on 427 sample patterns
- Covers topics such as admissions, courses, fees, scholarships, placements, hostel, transport, exams and contact details
- Confidence threshold with a fallback reply for questions it doesn't understand
- Chat-style desktop interface built with Tkinter

## Technologies Used
- Python
- NLTK (tokenization, lemmatization)
- TensorFlow / Keras
- NumPy
- Tkinter

## Project Structure
```
├── main.py              # Tkinter chat application
├── trainingData.py      # Prepares data and trains the model
├── intents.json         # Intents, patterns and responses
├── chatbotmodel.h5      # Trained model
├── words.pkl            # Vocabulary
└── classes.pkl          # Intent labels
```

## How It Works
1. Patterns in `intents.json` are tokenized and lemmatized with NLTK.
2. Each sentence is converted into a bag-of-words vector.
3. A neural network (128 → 64 → softmax layers with dropout) is trained to predict the intent.
4. At runtime, the user's message is converted into the same format and the model predicts an intent.
5. A random response from the matching intent is shown. If confidence is too low, a fallback message is shown.

## Requirements
- Python 3
- tensorflow
- nltk
- numpy

## How to Run
1. Install the packages:
   ```
   pip install tensorflow nltk numpy
   ```
2. (Optional) Retrain the model after editing `intents.json`:
   ```
   python trainingData.py
   ```
3. Start the chatbot:
   ```
   python main.py
   ```
   The required NLTK data is downloaded automatically on first run.

## Customizing
Edit `intents.json` to add new questions and answers, then run `trainingData.py` again to retrain the model.

## Credits
[If you adapted this from a tutorial or another project, mention it here. For example: "Based on [source]. I customized the intents, interface and ...".]

## Author
Prithiyangira Devi B
[LinkedIn link] | prithisai18@gmail.com
