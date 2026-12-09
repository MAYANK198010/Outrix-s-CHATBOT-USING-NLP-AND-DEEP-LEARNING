import os
import tkinter as tk
from tkinter import scrolledtext
import openai
from serpapi import GoogleSearch

# Your API keys here
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
SERPAPI_API_KEY = os.getenv("SERPAPI_API_KEY")



class ChatbotApp:
    def __init__(self, root):
        self.root = root
        self.root.title("AI Chatbot with Live Search")
        self.root.geometry("500x600")
        self.root.configure(bg="#142DE9")

        self.chat_display = scrolledtext.ScrolledText(root, state='disabled', bg="#34507a", fg="#c9d1d9", font=("Consolas", 13))
        self.chat_display.pack(padx=10, pady=10, fill=tk.BOTH, expand=True)

        frame = tk.Frame(root, bg="#12C663")
        frame.pack(fill=tk.X, padx=10, pady=10)

        self.user_input = tk.Entry(frame, font=("Consolas", 14), bg="#881fde", fg="#1782ec", insertbackground='white')
        self.user_input.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0,10), ipady=8)

        send_btn = tk.Button(frame, text="Send", command=self.send_message, bg="#238636", fg="white", font=("Consolas", 12), width=8)
        send_btn.pack(side=tk.RIGHT)

        self.user_input.bind("<Return>", lambda e: self.send_message())

    def append_text(self, text):
        self.chat_display.config(state=tk.NORMAL)
        self.chat_display.insert(tk.END, text)
        self.chat_display.see(tk.END)
        self.chat_display.config(state=tk.DISABLED)

    def web_search(self, query):
        params = {
            "engine": "google",
            "q": query,
            "api_key": SERPAPI_API_KEY,
            "num": 3
        }
        search = GoogleSearch(params)
        results = search.get_dict()
        snippets = []
        for result in results.get("organic_results", [])[:3]:
            snippet = result.get("snippet")
            if snippet:
                snippets.append(snippet)
        if not snippets:
            return "No relevant search results found."
        return "\n".join(snippets)

    def get_openai_response(self, prompt, context):
        try:
            messages = [
                {"role": "system", "content": "You are a helpful assistant answering based on provided search results."},
                {"role": "user", "content": f"Context: {context}\n\nQuestion: {prompt}\nAnswer:"}
            ]
            response = openai.OpenAI(api_key=OPENAI_API_KEY).chat.completions.create(
                model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
                messages=messages,
                max_tokens=250,
                temperature=0.6
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            return f"OpenAI API Error: {e}"

    def send_message(self):
        user_msg = self.user_input.get().strip()
        if not user_msg:
            return
        self.append_text(f"\nYou: {user_msg}\n")
        self.user_input.delete(0, tk.END)
        self.append_text("Bot: Searching the web...\n")
        self.root.update()

        # Search online
        search_results = self.web_search(user_msg)
        self.append_text(f"\nSearch results:\n{search_results}\n\nBot is thinking...\n")
        self.root.update()

        # Get OpenAI reply with search context
        bot_reply = self.get_openai_response(user_msg, search_results)

        # Remove "thinking..." and print actual reply
        self.remove_last_message("Bot: Searching the web...\n")
        self.remove_last_message("\nBot is thinking...\n")
        self.append_text(f"Bot: {bot_reply}\n")

    def remove_last_message(self, msg_text):
        self.chat_display.config(state=tk.NORMAL)
        content = self.chat_display.get("1.0", tk.END)
        if content.endswith(msg_text):
            content = content[:-len(msg_text)]
            self.chat_display.delete('1.0', tk.END)
            self.chat_display.insert(tk.END, content)
        self.chat_display.config(state=tk.DISABLED)

def main():
    if not OPENAI_API_KEY or not SERPAPI_API_KEY:
        raise SystemExit('Set OPENAI_API_KEY and SERPAPI_API_KEY before running the optional legacy chatbot.')
    root = tk.Tk()
    ChatbotApp(root)
    root.mainloop()

if __name__ == "__main__":
    main()
