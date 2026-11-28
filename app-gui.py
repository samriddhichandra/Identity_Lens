import tkinter as tk
from tkinter import font as tkfont
from tkinter import messagebox
import time
import math
import re
from pathlib import Path

from Detector import main_app
from create_classifier import train_classifer
from create_dataset import start_capture

ROOT = Path(__file__).resolve().parent

names = set()

C_BG      = "#0B0A10"
C_PANEL   = "#15121B"
C_PANEL2  = "#211A29"
C_EDGE    = "#382C42"
C_CYAN    = "#64D2FF"
C_GREEN   = "#64D2FF"
C_MAGENTA = "#E0A3FF"
C_RED     = "#FF6B9D"
C_AMBER   = "#E0A3FF"
C_TEXT    = "#F4EEF8"
C_DIM     = "#A79DAF"
FONT_UI   = "Segoe UI"
FONT_MONO = "Cascadia Mono"
FONT_HUD  = FONT_MONO

W, H = 960, 700
PAGE_H = H - 62


def sci_label(parent, text, size=11, fg=C_TEXT, bg=C_BG, bold=False, family=FONT_UI):
    weight = "bold" if bold else "normal"
    return tk.Label(parent, text=text, bg=bg, fg=fg, font=(family, size, weight))



def sci_entry(parent, width=26):
    return tk.Entry(parent, bg=C_PANEL2, fg=C_TEXT, insertbackground=C_CYAN,
                    font=(FONT_UI, 12), relief="flat", bd=0, width=width,
                    highlightbackground=C_EDGE, highlightcolor=C_MAGENTA,
                    highlightthickness=1)


def neon_button(parent, text, command, accent=C_CYAN, width=24):
    b = tk.Button(parent, text=text, command=command,
                  bg=C_PANEL, fg=C_TEXT, activebackground=C_PANEL2,
                  activeforeground=accent, font=(FONT_UI, 11, "bold"),
                  relief="flat", bd=0, padx=16, pady=11, cursor="hand2",
                  highlightthickness=1, highlightbackground=C_EDGE,
                  highlightcolor=accent, width=width)

    def _enter(e):
        b.config(fg=accent, bg=C_PANEL2)

    def _leave(e):
        b.config(fg=C_TEXT, bg=C_PANEL)

    b.bind("<Enter>", _enter)
    b.bind("<Leave>", _leave)
    return b


def glass_card(parent, x, y, width, height):
    """Create a matte, frosted-glass style panel with a hairline border."""
    return tk.Frame(parent, bg=C_PANEL, highlightthickness=1,
                    highlightbackground=C_EDGE, highlightcolor=C_EDGE,
                    bd=0, relief="flat", width=width, height=height).place(
                        x=x, y=y, width=width, height=height)


class StatusBar(tk.Frame):
    def __init__(self, parent):
        tk.Frame.__init__(self, parent, bg=C_BG, height=62,
                         highlightthickness=0)
        self.grid_propagate(False)
        sci_label(self, "NEURAL / ID", size=11, fg=C_TEXT, bold=True).place(x=30, y=19)
        sci_label(self, "FACE RECOGNITION", size=9, fg=C_DIM,
                  family=FONT_MONO).place(x=135, y=21)
        self.can = tk.Canvas(self, bg=C_BG, highlightthickness=0, width=250, height=62)
        self.can.place(x=W - 278, y=0)
        self.dot = self.can.create_oval(10, 24, 20, 34, fill=C_CYAN, outline="", tag="dot")
        self.can.create_text(30, 29, text="ONLINE", fill=C_CYAN,
                             font=(FONT_MONO, 9, "bold"), anchor="w")
        self.clock_txt = self.can.create_text(240, 29, text="00:00:00", fill=C_DIM,
                                              font=(FONT_MONO, 10), anchor="e")
        self._state = 0
        self.pulse()
        self.tick()

    def pulse(self):
        self._state = (self._state + 1) % 40
        alpha = (math.sin(self._state * 0.3) + 1) / 2
        g = int(107 + (229 - 107) * alpha)
        b = int(143 + (255 - 143) * alpha)
        self.can.itemconfig(self.dot, fill=f"#{0:02x}{g:02x}{b:02x}")
        self.after(40, self.pulse)

    def tick(self):
        self.can.itemconfig(self.clock_txt, text=time.strftime("%H:%M:%S"))
        self.after(1000, self.tick)


class MainUI(tk.Tk):
    def __init__(self, *args, **kwargs):
        tk.Tk.__init__(self, *args, **kwargs)
        global names
        try:
            with (ROOT / "nameslist.txt").open("r", encoding="utf-8") as f:
                for i in f.read().split():
                    if i:
                        names.add(i)
        except FileNotFoundError:
            (ROOT / "nameslist.txt").touch()
        self.title_font = tkfont.Font(family=FONT_UI, size=18, weight="bold")
        self.title("Neural ID | Face Recognition")
        self.resizable(False, False)
        self.geometry(f"{W}x{H}")
        self.configure(bg=C_BG)
        self.protocol("WM_DELETE_WINDOW", self.on_closing)
        self.active_name = None
        self.num_of_images = 0
        self.grid_rowconfigure(1, weight=1)
        self.grid_columnconfigure(0, weight=1)
        self.status = StatusBar(self)
        self.status.grid(row=0, column=0, sticky="ew")
        container = tk.Frame(self, bg=C_BG)
        container.grid(row=1, column=0, sticky="nsew")
        container.grid_rowconfigure(0, weight=1)
        container.grid_columnconfigure(0, weight=1)
        self.frames = {}
        for F in (StartPage, EnrollPage, VerifyPage, CapturePage, RecognizePage):
            page_name = F.__name__
            frame = F(parent=container, controller=self)
            self.frames[page_name] = frame
            frame.grid(row=0, column=0, sticky="nsew")
        self.show_frame("StartPage")

    def show_frame(self, page_name):
        frame = self.frames[page_name]
        frame.tkraise()
        if hasattr(frame, "on_show"):
            frame.on_show()

    def on_closing(self):
        if messagebox.askokcancel("SYSTEM SHUTDOWN", "Terminate neural session?"):
            global names
            with (ROOT / "nameslist.txt").open("w", encoding="utf-8") as f:
                for i in names:
                    f.write(i + "\n")
            self.destroy()


class BasePage(tk.Frame):
    def __init__(self, parent, controller, title, subtitle):
        tk.Frame.__init__(self, parent, bg=C_BG)
        self.controller = controller
        self.can = tk.Canvas(self, bg=C_BG, highlightthickness=0)
        self.can.place(x=0, y=0, relwidth=1, relheight=1)
        tk.Misc.lower(self.can)
        self._draw_hud(title, subtitle)

    def _draw_hud(self, title, subtitle):
        Wd, Hd = W, PAGE_H
        c = self.can
        c.delete("all")
        c.create_rectangle(0, 0, Wd, Hd, fill=C_BG, outline="")
        for x in range(0, Wd, 64):
            c.create_line(x, 0, x, Hd, fill="#100E15", width=1)
        for y in range(0, Hd, 64):
            c.create_line(0, y, Wd, y, fill="#100E15", width=1)
        c.create_line(Wd // 2 - 22, 30, Wd // 2 + 22, 30,
                      fill=C_MAGENTA, width=2)
        c.create_text(Wd // 2, 62, text=title, fill=C_TEXT,
                      font=(FONT_UI, 20, "bold"))
        c.create_text(Wd // 2, 91, text=subtitle, fill=C_DIM,
                      font=(FONT_MONO, 9))

    def center_x(self, w):
        return (W - w) // 2


class StartPage(BasePage):
    def __init__(self, parent, controller):
        BasePage.__init__(self, parent, controller,
                          "Welcome back",
                          "BIOMETRIC ACCESS  /  NEURAL ID")
        glass_card(self, 220, 156, 520, 390)
        button_width = 400
        x = self.center_x(button_width)
        y = 220
        neon_button(self, "01   Enroll new subject",
                    lambda: controller.show_frame("EnrollPage"), accent=C_CYAN,
                    width=30).place(x=x, y=y, width=button_width, height=48)
        neon_button(self, "02   Verify identity",
                    lambda: controller.show_frame("VerifyPage"), accent=C_MAGENTA,
                    width=30).place(x=x, y=y + 60, width=button_width, height=48)
        neon_button(self, "System diagnostics",
                    self._diagnostics, accent=C_MAGENTA, width=30).place(x=x, y=y + 120, width=button_width, height=48)
        neon_button(self, "Shut down", self.controller.on_closing,
                    accent=C_RED, width=30).place(x=x, y=y + 180, width=button_width, height=48)
        sci_label(self, "PRIVATE BIOMETRIC WORKSPACE", size=9,
                  fg=C_DIM, family=FONT_MONO).place(x=self.center_x(300), y=594)

    def _diagnostics(self):
        messagebox.showinfo("DIAGNOSTICS",
                            "Neural core: NOMINAL\n"
                            "Face recognizer (LBPH): ONLINE\n"
                            "Camera bus: DETECTED\n"
                            "Enrolled subjects: %d" % len(names))


class EnrollPage(BasePage):
    def __init__(self, parent, controller):
        BasePage.__init__(self, parent, controller,
                          "New enrollment",
                          "Add a subject to your local face recognition system")
        glass_card(self, 220, 145, 520, 360)
        sci_label(self, "Subject name", size=11, fg=C_DIM,
                  bold=True).place(x=320, y=194)
        self.user_name = sci_entry(self, width=30)
        self.user_name.place(x=320, y=220, width=320, height=40)
        self.user_name.focus_set()
        self.hint = sci_label(self, "", size=9, fg=C_DIM)
        self.hint.place(x=320, y=267)
        sci_label(self, "Letters, numbers, spaces, _ and - are supported.",
                  size=9, fg=C_DIM).place(x=320, y=267)
        neon_button(self, "Clear", self.clear, accent=C_DIM,
                    width=14).place(x=320, y=315, width=150, height=44)
        neon_button(self, "Back", lambda: controller.show_frame("StartPage"),
                    accent=C_RED, width=14).place(x=490, y=315, width=150, height=44)
        neon_button(self, "Start face capture", self.start_training,
                    accent=C_CYAN, width=24).place(x=320, y=378, width=320, height=48)

    def clear(self):
        self.user_name.delete(0, "end")
        self.hint.config(text="")

    def start_training(self):
        global names
        name = self.user_name.get().strip()
        if not re.fullmatch(r"[\w -]{1,40}", name, flags=re.UNICODE):
            messagebox.showerror("ACCESS DENIED", "Use 1–40 letters, numbers, spaces, _ or - for the name.")
            return
        if name == "None":
            messagebox.showerror("ACCESS DENIED", "Name cannot be 'None'")
            return
        elif name in names:
            messagebox.showerror("ACCESS DENIED", "Subject already enrolled!")
            return
        elif len(name) == 0:
            messagebox.showerror("ACCESS DENIED", "Designation cannot be empty!")
            return
        names.add(name)
        self.controller.active_name = name
        self.controller.frames["VerifyPage"].refresh_names()
        self.controller.frames["CapturePage"].refresh_target()
        self.controller.show_frame("CapturePage")

    def on_show(self):
        self.hint.config(text="")


class VerifyPage(BasePage):
    def __init__(self, parent, controller):
        BasePage.__init__(self, parent, controller,
                          "Verify identity",
                          "Select an enrolled subject to begin")
        glass_card(self, 220, 145, 520, 330)
        sci_label(self, "Enrolled subject", size=11, fg=C_DIM,
                  bold=True).place(x=310, y=195)
        self.user_name = sci_entry(self, width=22)
        self.user_name.place(x=310, y=223, width=180, height=40)
        self.menuvar = tk.StringVar(self)
        self.dropdown = tk.OptionMenu(self, self.menuvar, "")
        self.dropdown.config(bg=C_PANEL2, fg=C_TEXT, highlightthickness=1,
                             highlightbackground=C_EDGE, font=(FONT_UI, 10),
                             activebackground=C_PANEL2, activeforeground=C_CYAN,
                             relief="flat", bd=0)
        self.dropdown["menu"].config(bg=C_PANEL2, fg=C_TEXT,
                                     activebackground=C_PANEL, activeforeground=C_CYAN,
                                     font=(FONT_UI, 10), bd=0)
        self.dropdown.place(x=500, y=223, width=150, height=40)
        self.refresh_names()
        neon_button(self, "Clear", self.clear, accent=C_DIM,
                    width=14).place(x=310, y=295, width=150, height=44)
        neon_button(self, "Back", lambda: controller.show_frame("StartPage"),
                    accent=C_RED, width=14).place(x=500, y=295, width=150, height=44)
        neon_button(self, "Start verification", self.next_foo,
                    accent=C_CYAN, width=24).place(x=350, y=360, width=300, height=48)

    def next_foo(self):
        name = self.user_name.get().strip()
        if name == "None":
            messagebox.showerror("ERROR", "Name cannot be 'None'")
            return
        if len(name) == 0:
            name = self.menuvar.get()
        if not name or name == "":
            messagebox.showerror("ERROR", "No subject selected")
            return
        self.controller.active_name = name
        self.controller.show_frame("RecognizePage")

    def clear(self):
        self.user_name.delete(0, "end")

    def refresh_names(self):
        global names
        self.menuvar.set("")
        menu = self.dropdown["menu"]
        menu.delete(0, "end")
        for name in sorted(names):
            menu.add_command(label=name, command=tk._setit(self.menuvar, name))

    def on_show(self):
        self.refresh_names()
class CapturePage(BasePage):
    def __init__(self, parent, controller):
        BasePage.__init__(self, parent, controller,
                          "Face data capture",
                          "Build a balanced face dataset for this subject")
        glass_card(self, 210, 145, 540, 405)
        self.target_lbl = sci_label(self, "TARGET: --", size=11, fg=C_CYAN,
                                    bold=True, family=FONT_MONO)
        self.target_lbl.place(x=330, y=190, width=300)
        sci_label(self, "Images captured", size=10, fg=C_DIM,
                  bold=True).place(x=330, y=230, width=300)
        self.count_lbl = sci_label(self, "0 / 300", size=24, fg=C_CYAN,
                                   bold=True, family=FONT_MONO)
        self.count_lbl.place(x=330, y=257, width=300)
        bcy = 325
        neon_button(self, "Start camera capture", self.capimg,
                    accent=C_CYAN, width=24).place(x=320, y=bcy, width=320, height=48)
        neon_button(self, "Train face model", self.trainmodel,
                    accent=C_MAGENTA, width=24).place(x=320, y=bcy + 62, width=320, height=48)
        neon_button(self, "Back to home", lambda: controller.show_frame("StartPage"),
                    accent=C_RED, width=18).place(x=390, y=bcy + 128, width=180, height=44)
        self.status_msg = sci_label(self, "", size=10, fg=C_AMBER)
        self.status_msg.place(x=280, y=bcy + 184, width=400)

    def refresh_target(self):
        self.target_lbl.config(text="TARGET: " + (self.controller.active_name or "--"))
        self.count_lbl.config(text="0 / 300")
        self.status_msg.config(text="")

    def capimg(self):
        self.count_lbl.config(text="0 / 300")
        self.status_msg.config(text="STAND BY FOR CAPTURE INSTRUCTIONS...", fg=C_AMBER)
        messagebox.showinfo("INSTRUCTIONS", "We will capture 300 frames of your face.")
        try:
            x = start_capture(self.controller.active_name)
        except Exception as exc:
            messagebox.showerror("CAPTURE FAILED", str(exc))
            return
        self.controller.num_of_images = x
        self.count_lbl.config(text=f"{x} / 300", fg=C_GREEN)
        self.status_msg.config(text="DATASET CAPTURE COMPLETE", fg=C_GREEN)

    def trainmodel(self):
        if self.controller.num_of_images < 300:
            messagebox.showerror("INSUFFICIENT DATA",
                                 "Capture at least 300 images before training!")
            return
        self.status_msg.config(text="TRAINING NEURAL CLASSIFIER...", fg=C_AMBER)
        self.update_idletasks()
        try:
            train_classifer(self.controller.active_name)
        except Exception as exc:
            self.status_msg.config(text="TRAINING FAILED", fg=C_RED)
            messagebox.showerror("TRAINING FAILED", str(exc))
            return
        self.status_msg.config(text="CLASSIFIER TRAINED — READY FOR IDENTIFICATION",
                               fg=C_GREEN)
        messagebox.showinfo("SUCCESS", "The model has been successfully trained!")
        self.controller.show_frame("RecognizePage")


class RecognizePage(BasePage):
    def __init__(self, parent, controller):
        BasePage.__init__(self, parent, controller,
                          "Identity check",
                          "Live camera analysis")
        glass_card(self, 205, 145, 550, 410)
        self.target_lbl = sci_label(self, "ACTIVE SUBJECT: --", size=11,
                                    fg=C_MAGENTA, bold=True, family=FONT_MONO)
        self.target_lbl.place(x=285, y=184, width=390)
        bcy = 225
        button_width = 390
        neon_button(self, "START FACE RECOGNITION", self.openwebcam,
                    accent=C_CYAN, width=30).place(x=self.center_x(button_width), y=bcy, width=button_width)
        neon_button(self, "EMOTION RECOGNITION", self.run_emotion,
                    accent=C_MAGENTA, width=30).place(x=self.center_x(button_width), y=bcy + 56, width=button_width)
        neon_button(self, "AGE & GENDER ESTIMATE", self.run_age_gender,
                    accent=C_AMBER, width=30).place(x=self.center_x(button_width), y=bcy + 112, width=button_width)
        neon_button(self, "Back to home", lambda: controller.show_frame("StartPage"),
                    accent=C_RED, width=18).place(x=390, y=bcy + 184, width=180, height=44)
        sci_label(self, "Model setup: python download_models.py\nInstall requirements-optional.txt for emotion.",
                  size=9, fg=C_DIM, bold=False, family=FONT_MONO).place(x=260, y=480, width=440)

    def refresh_target(self):
        self.target_lbl.config(text="ACTIVE SUBJECT: " + (self.controller.active_name or "--"))

    def openwebcam(self):
        try:
            main_app(self.controller.active_name)
        except Exception as exc:
            messagebox.showerror("RECOGNITION FAILED", str(exc))

    def run_emotion(self):
        try:
            from gender_prediction import emotion
            emotion()
        except Exception as exc:
            messagebox.showerror("EMOTION RECOGNITION", str(exc))

    def run_age_gender(self):
        try:
            from gender_prediction import ageAndgender
            ageAndgender()
        except Exception as exc:
            messagebox.showerror("AGE & GENDER ESTIMATE", str(exc))

    def on_show(self):
        self.refresh_target()


if __name__ == "__main__":
    app = MainUI()
    try:
        app.iconbitmap(str(ROOT / "icon.ico"))
    except tk.TclError:
        pass
    app.mainloop()
