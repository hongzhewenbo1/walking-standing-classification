import os
import tkinter as tk
from tkinter import filedialog, messagebox

from dcaiti_2024.src.preprocess.extraction import (process_accelerometer_files,
                                                   process_directories)


class DirectorySelector:
    """
    A class to create a GUI component for selecting directories.

    This class creates a frame with buttons to select and remove directories,
    and a listbox to display selected directories.

    Args:
    master: The parent widget.
    label (int): The label associated with this selector.
    title (str): The title for this selector.
    all_selected_directories (set): The set of directories selected for all labels.
    """

    def __init__(self, master, label, title, all_selected_directories):
        self.directories = []
        self.frame = tk.Frame(master)
        self.frame.pack(pady=10)
        tk.Label(self.frame, text=title).pack(side=tk.LEFT)
        tk.Button(self.frame, text="Select Parent Directory", command=lambda: self.select_parent_directory(
            label)).pack(side=tk.LEFT, padx=10)
        tk.Button(self.frame, text="Remove Selected",
                  command=self.remove_selected).pack(side=tk.LEFT, padx=10)
        self.label = label
        self.all_selected_directories = all_selected_directories  # Set of directories already selected
        self.listbox = tk.Listbox(
            self.frame, width=70, height=5, selectmode=tk.EXTENDED)
        self.listbox.pack(side=tk.LEFT, padx=10)
        scrollbar = tk.Scrollbar(
            self.frame, orient="horizontal", command=self.listbox.xview)
        scrollbar.pack(side=tk.BOTTOM, fill=tk.X)
        self.listbox.config(xscrollcommand=scrollbar.set)

    def select_parent_directory(self, label):
        """
        Open a directory selection dialog to select the parent directory.
        Then, find all subdirectories inside and add them to the list.

        Args:
        label (int): The label associated with the selected directories.
        """
        parent_directory = filedialog.askdirectory(title=f"Select parent directory for label {label}", mustexist=True)
        
        if parent_directory:
            # Check if this parent directory is already selected for any label (global check)
            if parent_directory in self.all_selected_directories:
                messagebox.showwarning("Directory already selected", 
                                       "This directory has already been selected (possibly for another label). Please choose a different one.")
                return  # Prevent adding the directory if it is already selected for any label

            # Check if there are folders in the selected parent directory that contain the required CSV files
            valid_subfolders = []
            for subdir in os.listdir(parent_directory):
                subdir_path = os.path.join(parent_directory, subdir)
                if os.path.isdir(subdir_path):  # We are checking subfolders
                    required_files = ['Accelerometer.csv', 'Gyroscope.csv', 'Magnetometer.csv']
                    files_in_subdir = os.listdir(subdir_path)
                    
                    # Check if all required CSV files are present in the subfolder
                    if all(req_file in files_in_subdir for req_file in required_files):
                        valid_subfolders.append(subdir_path)

            if valid_subfolders:
                # If valid subfolders are found, add them to the list
                for subfolder in valid_subfolders:
                    if subfolder not in self.directories: # The date and time is automatically added to the folder names of the measurements, so if two parent folders contain subfolder that were named the same in your phone, you don't have to worry because the date and time are also added to them, so this if-statement won't disguard those cases.
                        self.directories.append(subfolder)
                        self.listbox.insert(tk.END, subfolder)
                # Add the new parent directory to the global set of selected directories
                self.all_selected_directories.add(parent_directory)
            else:
                # Display warning if no valid subfolders (with the required CSV files) are found
                messagebox.showwarning("No valid subfolders",
                                       "No valid subfolders found in the selected parent directory. Please ensure "
                                       "that the subfolders contain the necessary files (Accelerometer.csv, Gyroscope.csv, Magnetometer.csv).")

            print(f"Total directories for label {label}: {len(self.directories)}") 

    def remove_selected(self): # Note: this removes only subfolders, so if you decide to remove all subfolder from parent folder A, then you can't add the parent folder A again... 
        """Remove the selected directories from the list."""
        selected_indices = self.listbox.curselection()
        for index in reversed(selected_indices):
            self.listbox.delete(index)
            del self.directories[index]
        print(
            f"Total directories for label {self.label}: {len(self.directories)}")

    def get_directories(self):
        """Return the list of selected directories."""
        return self.directories


class AccelerometerWindow:
    """
    A class to create a window for processing accelerometer data.

    This class creates a new window with options to select directories containing
    magnetometer and accelerometer CSV files, set accelerometer threshold and window size,
    and process the selected files.

    Args:
    master: The parent widget.
    """

    def __init__(self, master):
        self.window = tk.Toplevel(master)
        self.window.title(
            "Select Directories with Magnetometer and Accelerometer CSV")
        self.window.geometry("600x500")

        self.directories = []
        self.listbox = tk.Listbox(
            self.window, width=70, height=15, selectmode=tk.EXTENDED)
        self.listbox.pack(pady=10)

        scrollbar = tk.Scrollbar(
            self.window, orient="horizontal", command=self.listbox.xview)
        scrollbar.pack(fill=tk.X)
        self.listbox.config(xscrollcommand=scrollbar.set)

        tk.Button(self.window, text="Select Directories",
                  command=self.select_directories).pack(pady=5)
        tk.Button(self.window, text="Remove Selected",
                  command=self.remove_selected).pack(pady=5)

        self.accel_thresh_frame = tk.Frame(self.window)
        self.accel_thresh_frame.pack(pady=5)
        tk.Label(self.accel_thresh_frame,
                 text="ACCEL_THRESH:").pack(side=tk.LEFT)
        self.accel_thresh_entry = tk.Entry(self.accel_thresh_frame, width=10)
        self.accel_thresh_entry.pack(side=tk.LEFT)
        self.accel_thresh_entry.insert(0, "1.5")  # Default value

        self.window_size_frame = tk.Frame(self.window)
        self.window_size_frame.pack(pady=5)
        tk.Label(self.window_size_frame,
                 text="WINDOW_SIZE:").pack(side=tk.LEFT)
        self.window_size_entry = tk.Entry(self.window_size_frame, width=10)
        self.window_size_entry.pack(side=tk.LEFT)
        self.window_size_entry.insert(0, "100")  # Default value

        tk.Button(self.window, text="Process Selected",
                  command=self.process_selected).pack(pady=5)

    def select_directories(self):
        """Open a directory selection dialog and add selected directories to the list."""
        new_directories = filedialog.askdirectory(
            title="Select directories with magnetometer and accelerometer CSV", mustexist=True)
        if new_directories:
            if new_directories not in self.directories:
                self.directories.append(new_directories)
                self.listbox.insert(tk.END, new_directories)

    def remove_selected(self):
        """Remove the selected directories from the list."""
        selected_indices = self.listbox.curselection()
        for index in reversed(selected_indices):
            self.listbox.delete(index)
            del self.directories[index]

    def process_selected(self):
        """Process the selected directories using the specified accelerometer threshold and window size."""
        output_directory = 'dcaiti_2024/data/extracted'
        os.makedirs(output_directory, exist_ok=True)
        accel_thresh = float(self.accel_thresh_entry.get())
        window_size = int(self.window_size_entry.get())
        process_accelerometer_files(
            self.directories, output_directory, accel_thresh, window_size)


class ExtractionGUI:
    """
    The main class for the Extraction GUI.

    This class sets up the main window of the application, including DirectorySelector
    instances for standing, walking, and shenanigan data, and buttons to process
    accelerometer data and all selected directories.

    Args:
    master: The root Tkinter window.
    """

    def __init__(self, master):
        self.master = master
        self.master.title("Data Extraction Tool")
        self.master.geometry("600x600")

        self.output_directory = 'dcaiti_2024/data/extracted'
        os.makedirs(self.output_directory, exist_ok=True)
        
        # Create a set to keep track of all selected directories globally
        self.all_selected_directories = set()

        self.standing_selector = DirectorySelector(
            self.master, 0, "Select standing directory (Label 0)", all_selected_directories=self.all_selected_directories)
        self.walking_selector = DirectorySelector(
            self.master, 1, "Select walking directory (Label 1)", all_selected_directories=self.all_selected_directories)
        #self.shenanigan_selector = DirectorySelector(
        #    self.master, 2, "Select shenanigan directory (Label 2)", all_selected_directories=self.all_selected_directories)

        tk.Button(self.master, text="Label with Accelerometer",
                  command=self.open_accelerometer_window).pack(pady=10)
        tk.Button(self.master, text="Process All Selected Directories",
                  command=self.process_all).pack(pady=10)

    def open_accelerometer_window(self):
        """Open the AccelerometerWindow for processing accelerometer data."""
        self.accelerometer_window = AccelerometerWindow(self.master)

    def process_all(self):
        """Process all selected directories for standing, walking, and shenanigan data."""
        process_directories(
            self.standing_selector.get_directories(), 0, self.output_directory)
        process_directories(
            self.walking_selector.get_directories(), 1, self.output_directory)
        #process_directories(
        #    self.shenanigan_selector.get_directories(), 2, self.output_directory)


def main():
    """Initialize and run the ExtractionGUI application."""
    root = tk.Tk()
    app = ExtractionGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
