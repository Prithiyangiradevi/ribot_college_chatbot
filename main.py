
import tkinter as tk
from tkinter import messagebox
import random
import json
import pickle
import numpy as np
import nltk
from nltk.stem import WordNetLemmatizer
from tensorflow.keras.models import load_model
from pathlib import Path


# ==========================================
# 1. LOAD CHATBOT FILES
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

def load_nltk_data():
    resources = {
        "tokenizers/punkt": "punkt",
        "tokenizers/punkt_tab": "punkt_tab",
        "corpora/wordnet": "wordnet"
    }

    for resource, package in resources.items():
        try:
            nltk.data.find(resource)
        except LookupError:
            nltk.download(package, quiet=True)


load_nltk_data()

lemmatizer = WordNetLemmatizer()

try:
    with open(BASE_DIR / "intents.json", "r", encoding="utf-8") as file:
        intents = json.load(file)

    with open(BASE_DIR / "words.pkl", "rb") as file:
        words = pickle.load(file)

    with open(BASE_DIR / "classes.pkl", "rb") as file:
        classes = pickle.load(file)

    model = load_model(str(BASE_DIR / "chatbotmodel.h5"))

except Exception as e:
    root = tk.Tk()
    root.withdraw()
    messagebox.showerror(
        "Loading Error",
        "Unable to load chatbot files.\n\n"
        "Make sure intents.json, words.pkl, classes.pkl "
        "and chatbotmodel.h5 are in the same folder.\n\n"
        f"Error: {e}"
    )
    root.destroy()
    raise SystemExit


# ==========================================
# 2. CHATBOT FUNCTIONS
# ==========================================

def clean_up_sentence(sentence):
    sentence_words = nltk.word_tokenize(sentence)

    sentence_words = [
        lemmatizer.lemmatize(word.lower())
        for word in sentence_words
    ]

    return sentence_words


def bag_of_words(sentence):
    sentence_words = clean_up_sentence(sentence)

    bag = [0] * len(words)

    for w in sentence_words:
        for i, word in enumerate(words):
            if word == w:
                bag[i] = 1

    return np.array(bag)


def predict_class(sentence):
    bow = bag_of_words(sentence)

    res = model.predict(np.array([bow]), verbose=0)[0]

    ERROR_THRESHOLD = 0.25

    results = [
        [i, r]
        for i, r in enumerate(res)
        if r > ERROR_THRESHOLD
    ]

    results.sort(key=lambda x: x[1], reverse=True)

    return_list = []

    for r in results:
        return_list.append({
            "intent": classes[r[0]],
            "probability": str(r[1])
        })

    return return_list


def get_response(intents_list, intents_json):

    if len(intents_list) == 0:
        return "Sorry, I didn't understand that. Could you rephrase your question?"

    tag = intents_list[0]["intent"]

    list_of_intents = intents_json["intents"]

    for i in list_of_intents:
        if i["tag"] == tag:
            return random.choice(i["responses"])

    return "Sorry, I didn't understand that. Please try another question."


def chatbot_response(message):
    try:
        if message.lower().strip() in ["bye", "goodbye", "exit", "quit"]:
            return "Goodbye! Thank you for chatting with Ribot. Have a great day!"

        ints = predict_class(message)

        return get_response(ints, intents)

    except Exception as e:
        print("Chatbot Error:", e)
        return "Sorry, something went wrong. Please try again."


# ==========================================
# 3. TKINTER CHATGPT-STYLE INTERFACE
# ==========================================

class RibotChatApp:

    def __init__(self, root):

        self.root = root

        self.root.title("Ribot - College Assistant")
        self.root.geometry("1100x720")
        self.root.minsize(800, 550)

        self.root.configure(bg="#212121")

        self.bg_color = "#212121"
        self.sidebar_color = "#171717"
        self.user_color = "#303030"
        self.bot_color = "#2A2A2A"
        self.text_color = "#ECECEC"
        self.muted_color = "#A0A0A0"
        self.accent_color = "#10A37F"

        self.create_interface()

        self.add_message(
            "bot",
            "Hello! Welcome to Ribot, your College Assistant.\n\n"
            "I can help you with courses, admissions, departments, "
            "fees, scholarships, placements, facilities and more.\n\n"
            "How can I help you today?"
        )

    # ======================================
    # MAIN INTERFACE
    # ======================================

    def create_interface(self):

        # Main layout

        self.main_frame = tk.Frame(
            self.root,
            bg=self.bg_color
        )

        self.main_frame.pack(fill="both", expand=True)

        # ==================================
        # LEFT SIDEBAR
        # ==================================

        self.sidebar = tk.Frame(
            self.main_frame,
            bg=self.sidebar_color,
            width=230
        )

        self.sidebar.pack(side="left", fill="y")
        self.sidebar.pack_propagate(False)

        # Logo / title

        tk.Label(
            self.sidebar,
            text="✦  Ribot",
            font=("Arial", 21, "bold"),
            bg=self.sidebar_color,
            fg="white"
        ).pack(anchor="w", padx=22, pady=(25, 8))

        tk.Label(
            self.sidebar,
            text="COLLEGE ASSISTANT",
            font=("Arial", 9, "bold"),
            bg=self.sidebar_color,
            fg=self.muted_color
        ).pack(anchor="w", padx=24, pady=(0, 25))

        # New Chat button

        self.new_chat_button = tk.Button(
            self.sidebar,
            text="＋  New Chat",
            font=("Arial", 11),
            bg="#303030",
            fg="white",
            activebackground="#404040",
            activeforeground="white",
            relief="flat",
            anchor="w",
            padx=15,
            pady=12,
            cursor="hand2",
            command=self.new_chat
        )

        self.new_chat_button.pack(
            fill="x",
            padx=12,
            pady=5
        )

        # Sidebar information

        tk.Label(
            self.sidebar,
            text="YOUR ASSISTANT",
            font=("Arial", 9, "bold"),
            bg=self.sidebar_color,
            fg=self.muted_color
        ).pack(anchor="w", padx=22, pady=(30, 10))

        tk.Label(
          self.sidebar,
          text="College Information\nAcademic Support\nStudent Services\nCareer Guidance",
          font=("Arial", 10),
          bg=self.sidebar_color,
          fg="#CCCCCC",
          justify="left"
        ).pack(anchor="w", padx=22)

        # Bottom sidebar

        tk.Frame(
            self.sidebar,
            bg="#404040",
            height=1
        ).pack(side="bottom", fill="x", padx=15, pady=15)

        tk.Label(
            self.sidebar,
            text="Ribot College Chatbot\nPowered by Python AI",
            font=("Arial", 9),
            bg=self.sidebar_color,
            fg=self.muted_color,
            justify="left"
        ).pack(side="bottom", anchor="w", padx=20, pady=(0, 20))

        # ==================================
        # RIGHT CHAT AREA
        # ==================================

        self.chat_area = tk.Frame(
            self.main_frame,
            bg=self.bg_color
        )

        self.chat_area.pack(
            side="right",
            fill="both",
            expand=True
        )

        # ==================================
        # TOP HEADER
        # ==================================

        self.header = tk.Frame(
            self.chat_area,
            bg=self.bg_color,
            height=65
        )

        self.header.pack(fill="x")
        self.header.pack_propagate(False)

        tk.Label(
            self.header,
            text="Ribot  ▾",
            font=("Arial", 15, "bold"),
            bg=self.bg_color,
            fg=self.text_color
        ).pack(side="left", padx=25, pady=18)

        tk.Label(
            self.header,
            text="College Enquiry Assistant",
            font=("Arial", 10),
            bg=self.bg_color,
            fg=self.muted_color
        ).pack(side="right", padx=25)

        tk.Frame(
            self.chat_area,
            bg="#383838",
            height=1
        ).pack(fill="x")

        # ==================================
        # CHAT MESSAGE AREA
        # ==================================

        self.chat_container = tk.Frame(
            self.chat_area,
            bg=self.bg_color
        )

        self.chat_container.pack(
            fill="both",
            expand=True
        )

        self.canvas = tk.Canvas(
            self.chat_container,
            bg=self.bg_color,
            highlightthickness=0
        )

        self.scrollbar = tk.Scrollbar(
            self.chat_container,
            orient="vertical",
            command=self.canvas.yview
        )

        self.message_frame = tk.Frame(
            self.canvas,
            bg=self.bg_color
        )

        self.message_window = self.canvas.create_window(
            (0, 0),
            window=self.message_frame,
            anchor="nw"
        )

        self.canvas.configure(
            yscrollcommand=self.scrollbar.set
        )

        self.canvas.pack(
            side="left",
            fill="both",
            expand=True
        )

        self.scrollbar.pack(
            side="right",
            fill="y"
        )

        self.message_frame.bind(
            "<Configure>",
            self.update_scroll_region
        )

        self.canvas.bind(
            "<Configure>",
            self.update_canvas_width
        )

        # Mouse wheel scrolling

        self.canvas.bind_all(
            "<MouseWheel>",
            self.mouse_scroll
        )

        # ==================================
        # BOTTOM INPUT AREA
        # ==================================

        

        # ==================================
        # CHATGPT STYLE INPUT AREA
        # ==================================

        self.input_outer = tk.Frame(
            self.chat_area,
            bg=self.bg_color
        )

        self.input_outer.pack(
            fill="x",
            padx=45,
            pady=(10, 20)
        )

        # Main white input container

        self.input_box = tk.Frame(
            self.input_outer,
            bg="white",
            highlightbackground="#DADCE0",
            highlightthickness=1,
            bd=0
        )

        self.input_box.pack(fill="x", ipady=5)

        # Plus button

        self.plus_button = tk.Button(
            self.input_box,
            text="+",
            font=("Arial", 23),
            bg="white",
            fg="#333333",
            activebackground="#F2F2F2",
            relief="flat",
            bd=0,
            cursor="hand2",
            command=lambda: None
        )

        self.plus_button.pack(
            side="left",
            padx=(12, 8),
            pady=3
        )

        # Message input

        self.message_input = tk.Text(
            self.input_box,
            height=1,
            font=("Arial", 13),
            bg="white",
            fg="#222222",
            insertbackground="#222222",
            relief="flat",
            bd=0,
            wrap="word",
            padx=5,
            pady=12
        )

        self.message_input.pack(
            side="left",
            fill="both",
            expand=True,
            pady=2
        )

        self.message_input.bind(
            "<Return>",
            self.enter_to_send
        )

        # Think option

        self.think_label = tk.Label(
            self.input_box,
            text="◉ Think",
            font=("Arial", 11),
            bg="white",
            fg="#888888",
            cursor="hand2"
        )

        self.think_label.pack(
            side="left",
            padx=10
        )

        # Microphone icon

        self.mic_button = tk.Button(
            self.input_box,
            text="🎙",
            font=("Arial", 15),
            bg="white",
            fg="#333333",
            activebackground="#F2F2F2",
            relief="flat",
            bd=0,
            cursor="hand2",
            command=lambda: None
        )

        self.mic_button.pack(
            side="left",
            padx=8
        )

        # Blue send button

        self.send_button = tk.Button(
            self.input_box,
            text="↑",
            font=("Arial", 19, "bold"),
            bg="#2875D2",
            fg="white",
            activebackground="#185DB5",
            activeforeground="white",
            relief="flat",
            bd=0,
            width=2,
            height=1,
            cursor="hand2",
            command=self.send_message
        )

        self.send_button.pack(
            side="right",
            padx=9,
            pady=5
        )

        # Bottom disclaimer

        tk.Label(
            self.input_outer,
            text="Ribot can make mistakes. Please verify important college information.",
            font=("Arial", 8),
            bg=self.bg_color,
            fg=self.muted_color
        ).pack(pady=(8, 0))

    # ======================================
    # ADD MESSAGE TO CHAT
    # ======================================

    def add_message(self, sender, message):

        row = tk.Frame(
            self.message_frame,
            bg=self.bg_color
        )

        row.pack(
            fill="x",
            padx=35,
            pady=12
        )

        if sender == "user":

            bubble_color = self.user_color
            anchor = "e"
            justify = "left"

        else:

            bubble_color = self.bot_color
            anchor = "w"
            justify = "left"

        bubble = tk.Frame(
            row,
            bg=bubble_color
        )

        bubble.pack(
            anchor=anchor,
            padx=5
        )

        # Sender name

        sender_name = "You" if sender == "user" else "Ribot"

        tk.Label(
            bubble,
            text=sender_name,
            font=("Arial", 9, "bold"),
            bg=bubble_color,
            fg=self.accent_color if sender == "bot" else "#FFFFFF"
        ).pack(
            anchor="w",
            padx=15,
            pady=(10, 2)
        )

        # Message text

        tk.Label(
            bubble,
            text=message,
            font=("Arial", 11),
            bg=bubble_color,
            fg=self.text_color,
            justify=justify,
            wraplength=570,
            padx=15,
            pady=10
        ).pack(
            anchor="w"
        )

        self.root.after(
            100,
            lambda: self.canvas.yview_moveto(1.0)
        )

    # ======================================
    # SCROLL FUNCTIONS
    # ======================================

    def update_scroll_region(self, event=None):

        self.canvas.configure(
            scrollregion=self.canvas.bbox("all")
        )

    def update_canvas_width(self, event):

        self.canvas.itemconfigure(
            self.message_window,
            width=event.width
        )

    def mouse_scroll(self, event):

        self.canvas.yview_scroll(
            int(-1 * (event.delta / 120)),
            "units"
        )

    # ======================================
    # SEND MESSAGE
    # ======================================

    def send_message(self):

        message = self.message_input.get(
            "1.0",
            "end-1c"
        ).strip()

        if not message:
            return

        # Show user message

        self.add_message(
            "user",
            message
        )

        self.message_input.delete(
            "1.0",
            "end"
        )

        self.send_button.config(
            state="disabled"
        )

        self.root.config(cursor="watch")
        self.root.update_idletasks()

        # Get chatbot response

        response = chatbot_response(message)

        # Show chatbot response

        self.add_message(
            "bot",
            response
        )

        self.root.config(cursor="")
        self.send_button.config(
            state="normal"
        )

        self.message_input.focus_set()

    # ======================================
    # ENTER KEY FUNCTION
    # ======================================

    def enter_to_send(self, event):

        if event.state & 0x0001:
            return

        self.send_message()

        return "break"

    # ======================================
    # NEW CHAT FUNCTION
    # ======================================

    def new_chat(self):

        for widget in self.message_frame.winfo_children():
            widget.destroy()

        self.add_message(
            "bot",
            "Hello! Welcome back to Ribot.\n\n"
            "What would you like to know about your college?"
        )

        self.message_input.delete(
            "1.0",
            "end"
        )

        self.message_input.focus_set()


# ==========================================
# 4. START APPLICATION
# ==========================================

if __name__ == "__main__":

    root = tk.Tk()

    app = RibotChatApp(root)

    root.mainloop()
