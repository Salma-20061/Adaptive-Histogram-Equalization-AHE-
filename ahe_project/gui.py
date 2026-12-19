import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk
import numpy as np

from image_utils import load_image, to_grayscale
from ahe import run_ahe
from visualization import show_histograms

# Maximum size of each image box. It shrinks automatically on small screens.
MAX_WIDTH = 450
MAX_HEIGHT = 450
MIN_BOX = 200

# Median filter window options shown in the GUI.
# None = no denoising (for clean images), otherwise the odd kernel size.
MEDIAN_OPTIONS = {
    "(no filter)": None,
    "(light noise)": 3,
    "(medium noise)": 5,
    "(heavy noise)": 7,
    "(very heavy noise)": 9,
}
DEFAULT_MEDIAN_OPTION = "(light noise)"

# ---------------- Theme ----------------
BG = "#f3f5f9"          # window background
HEADER = "#1e293b"      # top bar
HEADER_SUB = "#94a3b8"
CARD = "#ffffff"
BORDER = "#dbe1ea"
PLACEHOLDER = "#eef1f6"
TEXT = "#1e293b"
MUTED = "#64748b"
ACCENT = "#4f46e5"      # primary action
ACCENT_HOVER = "#4338ca"
SECONDARY = "#e8ebf5"
SECONDARY_HOVER = "#d9def0"

FONT = "Segoe UI"


class AHEApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Adaptive Histogram Equalization (CLAHE)")
        self.root.configure(bg=BG)
        self.root.resizable(True, True)

        # Current image box size (adjusted to the screen in fit_to_screen)
        self.box_w = MAX_WIDTH
        self.box_h = MAX_HEIGHT
        self.holders = []

        self.original_image = None
        self.enhanced_image = None

        self.original_photo = None
        self.enhanced_photo = None

        self.setup_style()
        self.create_widgets()
        self.create_buttons()
        self.set_status("Upload an image to get started.")
        self.fit_to_screen()

    # ------------------------------------------------------------ style
    def setup_style(self):
        style = ttk.Style()
        style.theme_use("clam")

        base = {"font": (FONT, 11, "bold"), "padding": (14, 7), "borderwidth": 0,
                "focusthickness": 0, "focuscolor": ""}

        style.configure("Primary.TButton", background=ACCENT, foreground="white", **base)
        style.map("Primary.TButton", background=[("active", ACCENT_HOVER)])

        style.configure("Secondary.TButton", background=SECONDARY, foreground=TEXT, **base)
        style.map("Secondary.TButton", background=[("active", SECONDARY_HOVER)])

        style.configure(
            "Median.TCombobox",
            fieldbackground=CARD, background=SECONDARY, foreground=TEXT,
            arrowcolor=TEXT, bordercolor=BORDER, lightcolor=CARD, darkcolor=CARD,
            padding=6, arrowsize=16,
        )
        style.map(
            "Median.TCombobox",
            fieldbackground=[("readonly", CARD)],
            foreground=[("readonly", TEXT)],
            selectbackground=[("readonly", CARD)],
            selectforeground=[("readonly", TEXT)],
        )
        self.root.option_add("*TCombobox*Listbox.font", (FONT, 11))
        self.root.option_add("*TCombobox*Listbox.selectBackground", ACCENT)

    # ---------------------------------------------------------- layout
    def create_widgets(self):
        # Header bar (compact)
        header = tk.Frame(self.root, bg=HEADER)
        header.pack(side="top", fill="x")
        tk.Label(
            header, text="Adaptive Histogram Equalization",
            font=(FONT, 16, "bold"), fg="white", bg=HEADER,
        ).pack(anchor="w", padx=24, pady=(10, 0))
        tk.Label(
            header, text="Median-filter denoising + CLAHE contrast enhancement",
            font=(FONT, 9), fg=HEADER_SUB, bg=HEADER,
        ).pack(anchor="w", padx=24, pady=(0, 10))

        # Status bar and toolbar are packed at the bottom first,
        # so they always stay visible even if the window is small.
        self.status_var = tk.StringVar()
        status = tk.Frame(self.root, bg=CARD, highlightbackground=BORDER, highlightthickness=1)
        status.pack(side="bottom", fill="x")
        tk.Label(
            status, textvariable=self.status_var, font=(FONT, 9),
            fg=MUTED, bg=CARD, anchor="w",
        ).pack(fill="x", padx=16, pady=4)

        self.buttons_frame = tk.Frame(
            self.root, bg=CARD, highlightbackground=BORDER, highlightthickness=1
        )
        self.buttons_frame.pack(side="bottom", padx=16, pady=(6, 10), fill="x")

        # Image cards (take the remaining space)
        self.images_frame = tk.Frame(self.root, bg=BG)
        self.images_frame.pack(side="top", expand=True, padx=16, pady=(10, 4))

        self.original_label = self.create_card(
            self.images_frame, 0, "Original Image", "No image loaded"
        )
        self.enhanced_label = self.create_card(
            self.images_frame, 1, "Enhanced Image (CLAHE)", "No image yet"
        )

    def fit_to_screen(self):
        """Shrink the image boxes if the window would be bigger than the screen."""
        self.root.update_idletasks()
        screen_w = self.root.winfo_screenwidth()
        screen_h = self.root.winfo_screenheight()

        # Leave room for the taskbar / title bar
        over_h = self.root.winfo_reqheight() - (screen_h - 110)
        over_w = self.root.winfo_reqwidth() - (screen_w - 30)
        shrink = max(over_h, over_w // 2, 0)
        if shrink > 0:
            self.box_h = max(MIN_BOX, self.box_h - shrink)
            self.box_w = max(MIN_BOX, self.box_w - shrink)
            for holder in self.holders:
                holder.config(width=self.box_w, height=self.box_h)
            self.root.update_idletasks()

        # Center the window
        w, h = self.root.winfo_reqwidth(), self.root.winfo_reqheight()
        x = max((screen_w - w) // 2, 0)
        y = max((screen_h - h) // 2 - 20, 0)
        self.root.geometry(f"+{x}+{y}")
        self.root.minsize(min(w, screen_w), min(h, screen_h))

    def create_card(self, parent, column, title, placeholder):
        card = tk.Frame(parent, bg=CARD, highlightbackground=BORDER, highlightthickness=1)
        card.grid(row=0, column=column, padx=8)

        tk.Label(
            card, text=title, font=(FONT, 13, "bold"), fg=TEXT, bg=CARD,
        ).pack(anchor="w", padx=16, pady=(8, 6))

        # Fixed-size area so the window never resizes when an image loads
        holder = tk.Frame(card, bg=PLACEHOLDER, width=self.box_w, height=self.box_h)
        holder.pack(padx=12, pady=(0, 12))
        self.holders.append(holder)
        holder.pack_propagate(False)

        label = tk.Label(
            holder, text=placeholder, font=(FONT, 11), fg=MUTED, bg=PLACEHOLDER,
        )
        label.place(relx=0.5, rely=0.5, anchor="center")
        return label

    def set_status(self, message: str):
        self.status_var.set(message)

    # ---------------------------------------------------------- images
    def array_to_photo(self, image_array: np.ndarray) -> ImageTk.PhotoImage:
        image_array = np.clip(image_array, 0, 255).astype(np.uint8)
        pil_image = Image.fromarray(image_array)
        pil_image.thumbnail((self.box_w, self.box_h))
        return ImageTk.PhotoImage(pil_image)

    def display_original(self, image_array: np.ndarray):
        self.original_image = image_array
        self.original_photo = self.array_to_photo(image_array)

        self.original_label.config(
            image=self.original_photo,
            text="",
        )

    def display_enhanced(self, image_array: np.ndarray):
        self.enhanced_image = image_array
        self.enhanced_photo = self.array_to_photo(image_array)

        self.enhanced_label.config(
            image=self.enhanced_photo,
            text="",
        )

    def clear_images(self):
        self.original_image = None
        self.enhanced_image = None
        self.original_photo = None
        self.enhanced_photo = None

        self.original_label.config(
            image="",
            text="No image loaded",
        )
        self.enhanced_label.config(
            image="",
            text="No image yet",
        )

    # --------------------------------------------------------- buttons
    def create_buttons(self):
        bar = tk.Frame(self.buttons_frame, bg=CARD)
        bar.pack(padx=12, pady=8)

        ttk.Button(
            bar, text="Upload Image", style="Secondary.TButton",
            command=self.upload_image, cursor="hand2",
        ).grid(row=0, column=0, padx=(0, 14))

        # Median filter window size selector
        tk.Label(
            bar, text="Median filter", font=(FONT, 11, "bold"), fg=TEXT, bg=CARD,
        ).grid(row=0, column=1, padx=(0, 8))

        self.median_var = tk.StringVar(value=DEFAULT_MEDIAN_OPTION)
        ttk.Combobox(
            bar,
            textvariable=self.median_var,
            values=list(MEDIAN_OPTIONS.keys()),
            state="readonly",
            width=18,
            font=(FONT, 11),
            style="Median.TCombobox",
        ).grid(row=0, column=2, padx=(0, 14))

        ttk.Button(
            bar, text="Enhance Image", style="Primary.TButton",
            command=self.apply_ahe, cursor="hand2",
        ).grid(row=0, column=3, padx=(0, 14))

        ttk.Button(
            bar, text="Show Histogram", style="Secondary.TButton",
            command=self.show_histogram, cursor="hand2",
        ).grid(row=0, column=4, padx=(0, 8))

        ttk.Button(
            bar, text="Save Image", style="Secondary.TButton",
            command=self.save_image, cursor="hand2",
        ).grid(row=0, column=5)

    def upload_image(self):
        path = filedialog.askopenfilename(
            filetypes=[("Image files", "*.png *.jpg *.jpeg *.bmp")]
        )
        if not path:
            return

        try:
            gray_image = to_grayscale(load_image(path))
        except Exception as exc:
            messagebox.showerror("Error", f"Failed to load image:\n{exc}")
            return

        self.display_original(gray_image)

        self.enhanced_image = None
        self.enhanced_photo = None
        self.enhanced_label.config(
            image="",
            text="No image yet",
        )
        h, w = gray_image.shape
        self.set_status(f"Loaded image ({w} x {h}). Choose a median filter and press Enhance Image.")

    def apply_ahe(self):
        if self.original_image is None:
            messagebox.showwarning("Warning", "Please upload an image first.")
            return

        try:
            kernel_size = MEDIAN_OPTIONS[self.median_var.get()]
            if kernel_size is None:
                enhanced = run_ahe(self.original_image, denoise=False)
            else:
                enhanced = run_ahe(
                    self.original_image, denoise=True, kernel_size=kernel_size
                )
        except Exception as exc:
            messagebox.showerror("Error", f"Failed to apply AHE:\n{exc}")
            return

        self.display_enhanced(enhanced)
        if kernel_size is None:
            self.set_status("Enhanced without median filter.")
        else:
            self.set_status(f"Enhanced with {kernel_size} x {kernel_size} median filter.")

    def show_histogram(self):
        if self.enhanced_image is None:
            messagebox.showwarning("Warning", "Please apply AHE first.")
            return

        show_histograms(self.original_image, self.enhanced_image)

    def save_image(self):
        if self.enhanced_image is None:
            messagebox.showwarning("Warning", "There is no enhanced image to save.")
            return

        path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg")],
        )
        if not path:
            return

        try:
            Image.fromarray(self.enhanced_image).save(path)
            messagebox.showinfo("Saved", "Image saved successfully.")
            self.set_status(f"Saved to {path}")
        except Exception as exc:
            messagebox.showerror("Error", f"Failed to save image:\n{exc}")