import tkinter as tk

from dcaiti_2024.gui.formatting_gui import FormattingGUI


def main():
    """
    Main function to run the formatting GUI.
    Initializes the Tkinter root window and starts the FormattingGUI application.
    """
    root = tk.Tk()
    FormattingGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
