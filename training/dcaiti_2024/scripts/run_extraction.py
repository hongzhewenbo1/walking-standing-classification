import tkinter as tk
import sys

from dcaiti_2024.gui.extraction_gui import ExtractionGUI


def main():
    """
    Main function to run the extraction GUI.
    Initializes the Tkinter root window and starts the ExtractionGUI application.
    """
    try:
        root = tk.Tk()
        root.title("Data Extraction GUI")
        ExtractionGUI(root)
        print("Data Extraction GUI started. Close the GUI window to exit.")
        root.mainloop()
    except Exception as e:
        print(f"An error occurred: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
