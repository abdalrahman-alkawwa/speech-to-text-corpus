# wer_app.py  --  pip install pandas jiwer   (tkinter ships with Python)
import re
import csv
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pathlib import Path

import pandas as pd
import jiwer

DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")

DIGIT_MAP = {**{0x0660 + i: ord(str(i)) for i in range(10)},      # Arabic-Indic ٠-٩
             **{0x06F0 + i: ord(str(i)) for i in range(10)},      # Persian ۰-۹
             0x066B: ord(".")}                                     # Arabic decimal separator ٫

# % sign, ٪, "percent", and spoken forms: بالمئة / بالمائة / بالمية / في المئة / في المية ...
PERCENT = re.compile(r"%|٪|\bpercent\b|(?<!\w)(?:ب|ف[يى]\s+)ال" r"م(?:ا?[ئي])[ةه](?!\w)", re.IGNORECASE)

# key, checkbox label, on by default
NORM_OPTIONS = [
    ("diacritics", "Remove diacritics (tashkeel)", True),
    ("tatweel",    "Remove tatweel (ـ)", True),
    ("alef",       "Unify alef (أ إ آ ٱ → ا)", True),
    ("ya",         "ى → ي", True),
    ("ta",         "ة → ه", True),
    ("hamza",      "ؤ → و , ئ → ي", True),
    ("hamza_alone", "Remove stand-alone hamza (ء)", True),
    ("digits",     "Unify digits (٥ → 5) & keep decimals", True),
    ("percent",    "Unify % / بالمئة / في المئة", True),
    ("punct",      "Remove punctuation", True),
    ("lower",      "Lowercase Latin letters", True),
    ("nonum",      "Ignore numbers (drop digit tokens)", False),
]

# Column groups match the video summary layout in Book.xlsx. Student files are
# assigned to these models in the order they are added to the app.
MODEL_GROUPS = [
    ("Model A : Whisper", "Model A"),
    ("Model B : Cohere", "Model B"),
    ("Model C : Gemma", "Model C"),
    ("Model D : Gemini", "Model D"),
    ("Model f : JAIS", "Model F"),
]


def clean_ws(text):
    return re.sub(r"\s+", " ", text).strip()


def normalize(text, o):
    """Apply the SAME rules to gold and student text. `o` maps option key -> bool."""
    if o["diacritics"]:
        text = DIACRITICS.sub("", text)
    if o["tatweel"]:
        text = text.replace("\u0640", "")
    if o["percent"]:
        text = PERCENT.sub(" \x01 ", text)                    # protected placeholder -> "%"
    if o["alef"]:
        text = re.sub("[إأآٱ]", "ا", text)
    if o["ya"]:
        text = text.replace("ى", "ي")
    if o["ta"]:
        text = text.replace("ة", "ه")
    if o["hamza"]:
        text = text.replace("ؤ", "و").replace("ئ", "ي")
    if o["hamza_alone"]:
        text = text.replace("ء", "")
    if o["digits"]:
        text = text.translate(DIGIT_MAP)                       # ٥ / ۵ -> 5, ٫ -> .
        text = re.sub(r"(?<=\d)[,٬](?=\d{3})", "", text)       # 1,000 -> 1000
        text = re.sub(r"(?<=\d)\.(?=\d)", "\x00", text)       # protect 2.3 from punctuation removal
    if o["lower"]:
        text = text.lower()
    if o["punct"]:
        text = re.sub(r"[^\w\s\x00\x01]", " ", text)
    text = clean_ws(text.replace("\x00", ".").replace("\x01", "%"))
    if o["nonum"]:
        text = clean_ws(" ".join(w for w in text.split() if w != "%" and not any(ch.isdigit() for ch in w)))
    return text


def guess_column(df):
    for key in ("final", "transcri", "text"):
        for c in df.columns:
            if key in str(c).lower():
                return c
    return df.columns[0]


class ColumnDialog(tk.Toplevel):
    """Pick which column to concatenate, with a live preview."""

    def __init__(self, parent, title, df):
        super().__init__(parent)
        self.title(title)
        self.df, self.result = df, None
        self.transient(parent)
        self.grab_set()

        


        f = ttk.Frame(self, padding=16)
        f.pack(fill="both", expand=True)
        ttk.Label(f, text="Column to concatenate:").pack(anchor="w")
        self.var = tk.StringVar(value=guess_column(df))
        #This creates a dropdown menu.
        #The user can select one of the available CSV columns but cannot type arbitrary text into it.
        cb = ttk.Combobox(f, textvariable=self.var, state="readonly",
                          values=[str(c) for c in df.columns], width=45)
        
        cb.pack(fill="x", pady=(4, 12))
        cb.bind("<<ComboboxSelected>>", lambda e: self.refresh())

        ttk.Label(f, text="Preview (first 3 rows):").pack(anchor="w")
        self.preview = tk.Text(f, height=6, width=60, wrap="word",
                               relief="flat", background="#f4f4f4")
        self.preview.pack(fill="both", pady=(4, 12))

        btns = ttk.Frame(f)
        btns.pack(anchor="e")
        ttk.Button(btns, text="Cancel", command=self.destroy).pack(side="left", padx=6)
        ttk.Button(btns, text="Use this column", command=self.ok).pack(side="left")
        self.refresh()
        self.wait_window()

    def refresh(self):
        col = self.var.get() #Get the currently selected column.
        # Access that column.
        # Remove missing values.
        # Convert values to strings.
        # Take the first three rows
        lines = self.df[col].dropna().astype(str).head(3).tolist()
        self.preview.configure(state="normal")
        self.preview.delete("1.0", "end")
        self.preview.insert("1.0", "\n".join(f"• {l[:120]}" for l in lines))
        self.preview.configure(state="disabled")

#The selected column is stored, and the dialog closes.
    def ok(self):
        self.result = self.var.get()
        self.destroy()


class TextDialog(tk.Toplevel):
    """Enter a gold-standard transcription directly."""

    def __init__(self, parent):
        super().__init__(parent)
        self.title("Enter gold standard text")
        self.result = None
        self.transient(parent)
        self.grab_set()

        frame = ttk.Frame(self, padding=16)
        frame.pack(fill="both", expand=True)
        ttk.Label(frame, text="Paste or type the gold-standard transcription:").pack(anchor="w")
        self.text = tk.Text(frame, height=12, width=70, wrap="word")
        self.text.pack(fill="both", expand=True, pady=(4, 12))

        buttons = ttk.Frame(frame)
        buttons.pack(anchor="e")
        ttk.Button(buttons, text="Cancel", command=self.destroy).pack(side="left", padx=6)
        ttk.Button(buttons, text="Use this text", command=self.ok).pack(side="left")
        self.wait_window()

    def ok(self):
        text = clean_ws(self.text.get("1.0", "end-1c"))
        if not text:
            messagebox.showwarning("Text required", "Enter a gold-standard transcription.", parent=self)
            return
        self.result = text
        self.destroy()


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Word Error Rate Evaluator")
        self.geometry("1120x780")
        self.minsize(900, 640)
        ttk.Style(self).theme_use("clam")

	
        self.gold = None          # Gold standard transcription and its metadata.
        self.video_id = tk.StringVar()
        self.students = []        # List of student/ASR transcription files.
        self.results = []         #Evaluation results for each file.
        self.opts = {k: tk.BooleanVar(value=d) for k, _, d in NORM_OPTIONS} #Current normalization checkbox states.
        self.view = tk.StringVar(value="norm") #Whether the user is viewing raw or normalized text.

        root = ttk.Frame(self, padding=14)
        root.pack(fill="both", expand=True)

        # --- 1. gold standard ---------------------------------------------
        g = ttk.LabelFrame(root, text="1. Gold standard", padding=10)
        g.pack(fill="x")
        ttk.Label(g, text="Video id:").pack(side="left")
        ttk.Entry(g, textvariable=self.video_id, width=24).pack(side="left", padx=(6, 12))
        self.gold_lbl = ttk.Label(g, text="No file selected", foreground="#777")
        self.gold_lbl.pack(side="left", fill="x", expand=True)
        ttk.Button(g, text="Enter text…", command=self.pick_gold_text).pack(side="right")
        ttk.Button(g, text="Choose CSV…", command=self.pick_gold).pack(side="right", padx=(0, 8))

        # --- 2. normalization ---------------------------------------------
        n = ttk.LabelFrame(root, text="2. Normalization ", padding=10)
        n.pack(fill="x", pady=(10, 0))
        for i, (k, label, _) in enumerate(NORM_OPTIONS):
            ttk.Checkbutton(n, text=label, variable=self.opts[k],
                            command=self.recompute).grid(row=i // 4, column=i % 4, sticky="w", padx=8, pady=2)

        # --- 3. students --------------------------------------------------
        s = ttk.LabelFrame(
            root,
            text="3. Student outputs — add files in order: Whisper, Cohere, Gemma, Gemini, JAIS",
            padding=10,
        )
        s.pack(fill="x", pady=10)
        bar = ttk.Frame(s)
        bar.pack(fill="x", pady=(0, 6))
        ttk.Button(bar, text="Add student CSV…", command=self.add_student).pack(side="left")
        ttk.Button(bar, text="Remove selected", command=self.remove_selected).pack(side="left", padx=8)

        cols = ("file", "column", "words", "WER", "CER", "Substitutions", "Deletions", "Insertions")
        self.tree = ttk.Treeview(s, columns=cols, show="headings", selectmode="browse", height=5)
        widths = (260, 140, 80, 90, 90, 60, 60, 60)
        for c, w in zip(cols, widths):
            self.tree.heading(c, text=c)
            self.tree.column(c, width=w, anchor="w" if c in ("file", "column") else "center")
        self.tree.pack(fill="x")
        self.tree.bind("<<TreeviewSelect>>", lambda e: self.show_texts())
        # --- footer -------------------------------------------------------
        foot = ttk.Frame(root)
        foot.pack(fill="x", pady=(10, 0))
        self.status = ttk.Label(foot, text="Choose a gold standard to begin.")
        self.status.pack(side="left")
        ttk.Button(foot, text="Export results…", command=self.export).pack(side="right")

        # --- 4. transcripts side by side -----------------------------------
        t = ttk.LabelFrame(root, text="4. Concatenated transcripts (select a student row to compare)", padding=10)
        t.pack(fill="both", expand=True)
        vbar = ttk.Frame(t)
        vbar.pack(fill="x", pady=(0, 6))
        ttk.Label(vbar, text="View:").pack(side="left")
        ttk.Radiobutton(vbar, text="Normalized (what WER uses)", value="norm", variable=self.view,
                        command=self.show_texts).pack(side="left", padx=8)
        ttk.Radiobutton(vbar, text="Raw", value="raw", variable=self.view,
                        command=self.show_texts).pack(side="left")

        panes = ttk.PanedWindow(t, orient="horizontal")
        panes.pack(fill="both", expand=True)
        self.gold_hdr, self.gold_txt = self.make_pane(panes, "Gold standard")
        self.stu_hdr, self.stu_txt = self.make_pane(panes, "Student")

       

    # ---- UI helpers ------------------------------------------------------
    #creates the two transcript display panels.
    def make_pane(self, panes, title):
        frame = ttk.Frame(panes)
        panes.add(frame, weight=1)
        hdr = ttk.Label(frame, text=title, font=("TkDefaultFont", 10, "bold"))
        hdr.pack(anchor="w")
        box = ttk.Frame(frame)
        box.pack(fill="both", expand=True)
        txt = tk.Text(box, wrap="word", relief="solid", borderwidth=1, background="#fafafa",
                      font=("TkDefaultFont", 11), state="disabled")
        txt.tag_configure("rtl", justify="right") #align text to the right for  Arabic.
        sb = ttk.Scrollbar(box, command=txt.yview)
        txt.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        txt.pack(side="left", fill="both", expand=True)
        return hdr, txt

    @staticmethod
    def set_text(widget, text):           #updates the contents of a text widget.
        
        widget.configure(state="normal")  #Enables editing temporarily.
        widget.delete("1.0", "end")       #Deletes the existing contents.
        widget.insert("1.0", text, "rtl") #Inserts the new text with right-to-left alignment.
        widget.configure(state="disabled") #Disables editing again.

    def selected_index(self):          #determines which student row is currently selected.
        sel = self.tree.selection()
        return self.tree.index(sel[0]) if sel else None

    def show_texts(self): #controls what appears in the two transcript panels.
        key = "norm" if self.view.get() == "norm" else "raw"
        label = "normalized" if key == "norm" else "raw"
        if self.gold:
            txt = self.gold[key]
            self.gold_hdr.configure(text=f"Gold standard ({label}) — {len(txt.split())} words")
            self.set_text(self.gold_txt, txt)
        else:
            self.gold_hdr.configure(text="Gold standard")
            self.set_text(self.gold_txt, "")
        idx = self.selected_index()
        if idx is not None and idx < len(self.students):
            st = self.students[idx]
            txt = st[key]
            self.stu_hdr.configure(text=f"{Path(st['path']).name} ({label}) — {len(txt.split())} words")
            self.set_text(self.stu_txt, txt)
        else:
            self.stu_hdr.configure(text="Student")
            self.set_text(self.stu_txt, "")

    # ---- file loading ----------------------------------------------------
    #handles file selection and reading.
    def load(self, title):
        #Opens a file selection window.
        path = filedialog.askopenfilename(title=title, filetypes=[("CSV files", "*.csv"), ("All files", "*.*")])
        if not path:
            return None
        try:
            df = pd.read_csv(path, encoding="utf-8-sig") #reads the CSV file and creates a Pandas DataFrame.
        except Exception as e:
            messagebox.showerror("Could not read file", str(e))
            return None
        #The user chooses the transcription column.
        col = ColumnDialog(self, Path(path).name, df).result
        if col is None:
            return None
        raw = clean_ws(" ".join(df[col].dropna().astype(str))) #Retrieves all non-empty transcription values as strings , 
                                                               #then concatenates all rows into one continuous string, separated by spaces.
        return {"path": path, "col": col, "raw": raw, "norm": ""}

    def pick_gold(self):
        item = self.load("Choose gold standard CSV")
        if not item:
            return
        self.gold = item
        self.gold_lbl.configure(text=f"{Path(item['path']).name}  •  '{item['col']}'", foreground="#000")
        self.recompute()

    def pick_gold_text(self):
        text = TextDialog(self).result
        if text is None:
            return
        self.gold = {"path": "Pasted text", "col": "Text", "raw": text, "norm": ""}
        self.gold_lbl.configure(text="Pasted text", foreground="#000")
        self.recompute()

    def add_student(self):
        if not self.gold:
            messagebox.showinfo("Gold standard needed", "Choose the gold standard first.")
            return
        item = self.load("Choose student CSV")
        if not item:
            return
        self.students.append(item)
        self.recompute(select=len(self.students) - 1)

    def remove_selected(self):
        idx = self.selected_index()
        if idx is not None:
            del self.students[idx]
            self.recompute()

    # ---- core ------------------------------------------------------------
    def recompute(self, select=None):
        #determines which student should remain selected after the table is refreshed.
        keep = select if select is not None else self.selected_index()
        o = {k: v.get() for k, v in self.opts.items()}

        self.tree.delete(*self.tree.get_children())            #Clear the previous results
        self.results = []
        if not self.gold:
            self.show_texts()
            return

        self.gold["norm"] = normalize(self.gold["raw"], o)     #Normalize the gold standard
        ref = self.gold["norm"]
        ids = []
        for st in self.students:
            st["norm"] = normalize(st["raw"], o)
            hyp = st["norm"]
            name = Path(st["path"]).name
            try:
                out = jiwer.process_words(ref, hyp)
                row = { "file": name,                           #Student CSV filename.
                        "column": st["col"],                    #Column used for evaluation.
                        "words": len(hyp.split()),              #Number of words in the normalized ASR output.
                       "WER": round(out.wer, 4),                #Word Error Rate.
                       "CER": round(jiwer.cer(ref, hyp), 4),    #Character Error Rate.
                       "Substitutions": out.substitutions,      #Number of substitutions 
                       "Deletions": out.deletions,              #Number of deletions 
                       "Insertions": out.insertions}            #Number of insertions 
            except Exception:
                row = {"file": name, "column": st["col"], "words": len(hyp.split()),
                       "WER": "n/a", "CER": "n/a", "Substitutions": "", "Deletions": "", "Insertions": ""}
            self.results.append(row)
            shown = dict(row)
            if isinstance(row["WER"], float):
                shown["WER"], shown["CER"] = f"{row['WER']:.3%}", f"{row['CER']:.3%}"
            ids.append(self.tree.insert("", "end", values=tuple(shown.values())))

        if keep is not None and keep < len(ids):
            self.tree.selection_set(ids[keep])
        self.show_texts()
        self.status.configure(text=f"{len(self.students)} student file(s) evaluated.")

    def export(self):
        if not self.results:
            messagebox.showinfo("Nothing to export", "Add at least one student file first.")
            return
        video_id = self.video_id.get().strip()
        if not video_id:
            messagebox.showwarning("Video id required", "Enter the video id before exporting.")
            return
        if len(self.results) > len(MODEL_GROUPS):
            messagebox.showwarning("Too many model files", "The workbook layout supports five model output files.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".csv", initialfile="wer_results.csv",
                                            filetypes=[("CSV files", "*.csv")])
        if path:
            fields = ["Video id"]
            row = {"Video id": video_id}
            for (model_title, model_key), result in zip(MODEL_GROUPS, self.results):
                fields.extend([f"{model_key} WER", f"{model_key} CER",
                               f"{model_key} Substitutions/Deletions/Insertions"])
                row[f"{model_key} WER"] = result["WER"]
                row[f"{model_key} CER"] = result["CER"]
                row[f"{model_key} Substitutions/Deletions/Insertions"] = "/".join(
                    str(result[key]) for key in ("Substitutions", "Deletions", "Insertions")
                )
            # Include every workbook model column even when a file was not added.
            for model_title, model_key in MODEL_GROUPS[len(self.results):]:
                fields.extend([f"{model_key} WER", f"{model_key} CER",
                               f"{model_key} Substitutions/Deletions/Insertions"])
                row.update({f"{model_key} WER": "", f"{model_key} CER": "",
                            f"{model_key} Substitutions/Deletions/Insertions": ""})
            with open(path, "w", newline="", encoding="utf-8-sig") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                writer.writerow(row)
            self.status.configure(text=f"Saved {Path(path).name}")


if __name__ == "__main__":
    App().mainloop()
