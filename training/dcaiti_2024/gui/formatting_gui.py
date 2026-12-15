import os
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from dcaiti_2024.src.preprocess.formatting import (combine_csv_files,
                                                   format_data)


class CSVSelector:
    """
    A class to create a GUI component for selecting CSV files.

    This class creates a frame with buttons to select and remove CSV files,
    a listbox to display selected files, and an entry field for the output file name.

    Args:
    master: The parent widget.
    title (str): The title for this selector.
    default_output_name (str): The default name for the output file.
    all_files_set (set): A set to keep track of all selected files across selectors.
    """

    def __init__(self, master, title, default_output_name, all_files_set):
        self.files = []
        self.frame = tk.Frame(master)
        self.frame.pack(pady=10)
        tk.Label(self.frame, text=title).pack()
        tk.Button(self.frame, text="Select CSV Files",
                  command=self.select_files).pack(pady=5)
        tk.Button(self.frame, text="Remove Selected",
                  command=self.remove_selected).pack(pady=5)

        self.output_frame = tk.Frame(self.frame)
        self.output_frame.pack(pady=5)
        tk.Label(self.output_frame, text="Output file name:").pack(side=tk.LEFT)
        self.output_entry = tk.Entry(self.output_frame, width=30)
        self.output_entry.pack(side=tk.LEFT)
        self.output_entry.insert(0, default_output_name)

        self.listbox = tk.Listbox(
            self.frame, width=70, height=5, selectmode=tk.EXTENDED)
        self.listbox.pack(pady=5)
        scrollbar = tk.Scrollbar(
            self.frame, orient="horizontal", command=self.listbox.xview)
        scrollbar.pack(fill=tk.X)
        self.listbox.config(xscrollcommand=scrollbar.set)

        self.all_files_set = all_files_set # occurs before select_files (all __init__ code lines are processed before select_files occurs. select_files is only triggered when the corresponding button is clicked by the user) 

    def select_files(self):
        new_files = filedialog.askopenfilenames(
            title="Select CSV files",
            filetypes=[("CSV files", "*.csv")],
            initialdir='dcaiti_2024/data/extracted'
        )
        for file in new_files:
            if file in self.all_files_set:
                messagebox.showwarning(
                    "Duplicate File", f"The file {os.path.basename(file)} has already been added to another set.")
            elif file not in self.files:
                self.files.append(file)
                self.all_files_set.add(file)
                self.listbox.insert(tk.END, os.path.basename(file))

    def remove_selected(self):
        selected_indices = self.listbox.curselection()
        for index in reversed(selected_indices):
            file = self.files[index]
            self.listbox.delete(index)
            self.files.remove(file)
            self.all_files_set.remove(file)

    def get_files(self):
        return self.files


class FormatWindow:
    """
    A class to create a window for formatting combined data.

    This class creates a new window with fields to select train/val and test files,
    set window size and train/val split, and a button to start the formatting process.

    Args:
    master: The parent widget.
    """

    def __init__(self, master):
        self.window = tk.Toplevel(master)
        self.window.title("Format Combined Data")
        self.window.geometry("600x450")
        
        # Make the second window transient to the main window
        self.window.transient(master)
        self.window.grab_set()  # Ensure focus stays on this window until closed

        self.train_val_file = tk.StringVar()
        self.test_file = tk.StringVar()

        tk.Label(self.window, text="Select Train/Val File:").pack(pady=5)
        tk.Entry(self.window, textvariable=self.train_val_file,
                 width=50).pack(side=tk.TOP)
        tk.Button(self.window, text="Browse", command=lambda: self.browse_file(
            self.train_val_file)).pack(pady=5)

        tk.Label(self.window, text="Select Test File:").pack(pady=5)
        tk.Entry(self.window, textvariable=self.test_file,
                 width=50).pack(side=tk.TOP)
        tk.Button(self.window, text="Browse", command=lambda: self.browse_file(
            self.test_file)).pack(pady=5)

        tk.Label(self.window, text="Window Size:").pack(pady=5)
        self.window_size_entry = tk.Entry(self.window, width=10)
        self.window_size_entry.pack()
        self.window_size_entry.insert(0, "100")

        tk.Label(self.window, text="Train/Val Split:").pack(pady=5)
        self.split_entry = tk.Entry(self.window, width=10)
        self.split_entry.pack()
        self.split_entry.insert(0, "0.8")

        tk.Button(self.window, text="Format Data",
                  command=self.start_formatting).pack(pady=10)

        self.progress_frame = tk.Frame(self.window)
        self.progress_frame.pack(pady=10)
        self.progress_label = tk.Label(
            self.progress_frame, text="Formatting data...")
        self.progress = ttk.Progressbar(
            self.progress_frame, orient="horizontal", length=200, mode="indeterminate")

    def browse_file(self, string_var):
        filename = filedialog.askopenfilename(
            title="Select CSV file",
            filetypes=[("CSV files", "*.csv")],
            initialdir='dcaiti_2024/data/combined'
        )
        string_var.set(filename)

    def start_formatting(self):
        train_val_file = self.train_val_file.get()
        test_file = self.test_file.get()
        window_size = int(self.window_size_entry.get())
        split = float(self.split_entry.get())

        if not train_val_file or not test_file:
            messagebox.showerror(
                "Error", "Please select both train/val and test files.")
            return

        self.progress_label.pack()
        self.progress.pack()
        self.progress.start()

        threading.Thread(target=self.format_data, args=(
            train_val_file, test_file, window_size, split), daemon=True).start()

    def format_data(self, train_val_file, test_file, window_size, split):
        try:
            format_data(train_val_file, test_file, window_size, split)
            self.window.after(0, self.formatting_complete)
        except Exception as e:
            self.window.after(0, lambda e=e: self.formatting_error(str(e)))

    def formatting_complete(self):
        self.progress.stop()
        self.progress_label.pack_forget()
        self.progress.pack_forget()
        messagebox.showinfo(
            "Success", f"Data formatting completed successfully!\nFormatted data saved in: dcaiti_2024/data/formatted")

    def formatting_error(self, error_message):
        self.progress.stop()
        self.progress_label.pack_forget()
        self.progress.pack_forget()
        messagebox.showerror(
            "Error", f"An error occurred during formatting:\n{error_message}")


class FormattingGUI:
    """
    The main class for the Formatting GUI.

    This class sets up the main window of the application, including two CSVSelector
    instances for train/val and test sets, and buttons to process files and open
    the formatting window.

    Args:
    master: The root Tkinter window.
    """

    def __init__(self, master):
        self.master = master
        self.master.title("CSV File Selector for Formatting")
        self.master.geometry("600x700")

        self.all_files_set = set()

        self.train_val_selector = CSVSelector(
            self.master, "Select CSV files for Training/Validation Set", "train_val_combined.csv", self.all_files_set)
        self.test_selector = CSVSelector(
            self.master, "Select CSV files for Test Set", "test_combined.csv", self.all_files_set)

        tk.Button(self.master, text="Process Files",
                  command=self.process_files).pack(pady=10)
        tk.Button(self.master, text="Format Combined Data",
                  command=self.open_format_window).pack(pady=10)

    def process_files(self):
        train_val_files = self.train_val_selector.get_files()
        test_files = self.test_selector.get_files()

        if not train_val_files or not test_files:
            messagebox.showerror("Error", "Please select files for both sets.")
            return

        output_directory = 'dcaiti_2024/data/combined'
        os.makedirs(output_directory, exist_ok=True)

        train_val_output = os.path.join(
            output_directory, self.train_val_selector.output_entry.get())
        test_output = os.path.join(
            output_directory, self.test_selector.output_entry.get())

        combine_csv_files(train_val_files, train_val_output)
        combine_csv_files(test_files, test_output)

        print(
            f"Files combined successfully.\nTrain/Val set: {train_val_output}\nTest set: {test_output}")

    def open_format_window(self):
        FormatWindow(self.master)


def main():
    root = tk.Tk()
    app = FormattingGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
