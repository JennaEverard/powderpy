#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Dec 30 18:13:10 2024

@author: jennaeverard
"""

import tkinter as tk
from tkinter import filedialog

import ttkbootstrap as ttk
from ttkbootstrap.constants import *

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

class powderpy:
    def __init__(self, root):
        self.root = root
        self.root.title("Powderpy")

        # Initialize variables
        self.data = None
        
        self.d_spacing = None
        self.intensity = None
        
        self.main_frame = ttk.Frame(root,padding = 10)
        self.main_frame.pack(fill=BOTH, expand=True)

        # Create header frame
        self.header_frame = ttk.Frame(self.main_frame, padding = 10)
        self.header_frame.pack(fill=X)
        
        # Header
        self.header = ttk.Label(master=self.header_frame, text="Powderpy")
        self.header.pack()
        
        self.content_frame = ttk.Frame(self.main_frame)
        self.content_frame.pack(fill=BOTH, expand=True)
        
        # Create left pane
        self.left_pane = ttk.Frame(self.content_frame, padding = 10)
        self.left_pane.pack(side=LEFT, fill=Y)

        # Close Button
        self.close_button = ttk.Button(self.left_pane, text = "Close", 
                                       bootstyle = DANGER, command=self.close_app)
        self.close_button.pack(pady = 10,side = BOTTOM)
        
        # Theme Toggle Checkboxes
        self.theme_var = tk.StringVar(value = "dark")
        self.light_theme_checkbox = ttk.Radiobutton(
            self.left_pane, text = "Light Theme", variable = self.theme_var,
            value = "light", command = self.change_theme
        )
        self.light_theme_checkbox.pack(pady = 10, anchor = 'w', padx = 10,side = BOTTOM)
        self.dark_theme_checkbox = ttk.Radiobutton(
            self.left_pane, text = "Dark Theme", variable = self.theme_var,
            value = "dark", command = self.change_theme
        )
        self.dark_theme_checkbox.pack(pady = 10, anchor = 'w', padx = 10, side = BOTTOM)

        # Create right pane
        self.right_pane = ttk.Frame(self.content_frame, padding = 10)
        self.right_pane.pack(side = RIGHT, fill = BOTH, expand = True)
        
        # Notebook
        self.notebook = ttk.Notebook(self.right_pane)
        self.notebook.pack(fill = BOTH, expand = True)
        
        # Create Tabs
        self.tab1 = ttk.Frame(self.notebook, padding = 10)
        self.tab2 = ttk.Frame(self.notebook, padding = 10)
        self.tab3 = ttk.Frame(self.notebook, padding = 10)
        
        self.notebook.add(self.tab1, text = "Background Correction")
        self.notebook.add(self.tab2, text = "Peak Detection")
        self.notebook.add(self.tab3, text = "Peak Identification")
        
        self.create_tab2_layout()
        
        self.root.protocol("WM_DELETE_WINDOW", self.close_app)
            
    def create_tab2_layout(self):
        
        # --------------------------------------------------------------------------
        
        self.t2_f1 = ttk.LabelFrame(self.tab2, text = "Experimental XRD: ")
        self.t2_f1.grid(row = 0, column = 0, columnspan = 2, sticky = "nsew", 
                        padx = 10, pady = 10)
        
        self.t2_f2 = ttk.LabelFrame(self.tab2, text = "XRD Inputs: ")
        self.t2_f2.grid(row = 1, column = 0, sticky = "nsew", padx = 10, pady = 10)
        self.t2_b1 = ttk.Button(self.t2_f2, text = "Load CSV", command = self.load_t2_xrd_csv)
        self.t2_b1.grid(row = 0, column = 0, padx = 5, pady = 5)
        self.t2_i1_label = ttk.Label(self.t2_f2, text = "Wavelength (Å): ")
        self.t2_i1_label.grid(row = 1, column = 0, padx = 5, pady = 5)
        self.t2_i1 = ttk.Entry(self.t2_f2, width = 15)
        self.t2_i1.grid(row = 1, column = 1, padx = 5, pady = 5 )
        
        self.t2_f3 = ttk.LabelFrame(self.tab2, text = "XRD Peaks: ")
        self.t2_f3.grid(row = 1, column = 1, sticky = "nsew", padx = 10, pady = 10)
        self.t2_table = ttk.Treeview(self.t2_f3, columns = ("two-theta", "d-spacing"),
                                     show = "headings", height = 8)
        self.t2_table.heading("two-theta", text = "Peak 2θ (°)")
        self.t2_table.heading("d-spacing", text = "Peak d-spacing (Å)")
        self.t2_table.column("two-theta", width = 120, anchor = "center")
        self.t2_table.column("d-spacing", width = 140, anchor = "center")
        self.t2_table.grid(row = 0, column = 0, sticky = "nsew")
        self.t2_scroll = ttk.Scrollbar(self.t2_f3, orient = "vertical", 
                                       command = self.t2_table.yview)
        self.t2_scroll.grid(row = 0, column = 1, sticky = "ns")
        self.t2_table.configure(yscrollcommand = self.t2_scroll.set)
        self.t2_f3.grid_rowconfigure(0, weight = 1)
        self.t2_f3.grid_columnconfigure(0, weight = 1)
        
        self.tab2.grid_columnconfigure(0, weight = 1)
        self.tab2.grid_columnconfigure(1, weight = 1)
        self.tab2.grid_rowconfigure(0, weight = 3)
        self.tab2.grid_rowconfigure(1, weight = 1)
            
        # --------------------------------------------------------------------------
        
        self.t2_fig = plt.Figure(figsize = (8,4), dpi = 100)
        self.t2_ax = self.t2_fig.add_subplot(111)
        
        self.t2_canvas = FigureCanvasTkAgg(self.t2_fig, master = self.t2_f1)
        self.t2_canvas_widget = self.t2_canvas.get_tk_widget()
        self.t2_canvas_widget.pack(fill = BOTH, expand = True)
        
        self.update_xrd_graph()
        
            
    def load_t2_xrd_csv(self):
        # Open file dialog to load CSV
        file_path = filedialog.askopenfilename(filetypes=[("CSV files", "*.csv")])
        if file_path:
            data = pd.read_csv(file_path)
            self.d_spacing = data.iloc[:, 0].to_numpy(dtype=float)
            self.intensity = data.iloc[:, 1].to_numpy(dtype=float)
            self.update_xrd_graph()
                
    def update_xrd_graph(self):
        
        self.t2_ax.clear()
        
        if self.d_spacing is not None and self.intensity is not None:
            
            # plot
            self.t2_ax.plot(self.d_spacing, self.intensity, color = '#e85375', linewidth = 1)
        
        self.t2_ax.set_xlabel("2θ (°)")
        self.t2_ax.set_ylabel("Intensity (au)")
        self.t2_ax.set_title("Experimental XRD Pattern")
        
        self.t2_ax.grid(True, linestyle = '--', alpha = 0.3)
        self.update_graph_theme()
        
        self.t2_fig.tight_layout()
        self.t2_canvas.draw_idle()
        
    def update_graph_theme(self):
        if self.theme_var.get() == "dark":
            bg_color = "#2b3e50"
            text_color = "white"
            grid_color = "#647586"
        else:
            bg_color = "white"
            text_color = "#343a40"
            grid_color = "#cccccc"
        
        self.t2_fig.patch.set_facecolor(bg_color)
        self.t2_ax.set_facecolor(bg_color)
        self.t2_ax.xaxis.label.set_color(text_color)
        self.t2_ax.yaxis.label.set_color(text_color)
        self.t2_ax.title.set_color(text_color)
        self.t2_ax.tick_params(axis = "both", colors = text_color)
        for spine in self.t2_ax.spines.values():
            spine.set_color(text_color)
        self.t2_ax.grid(True, color = grid_color, linestyle = "--", alpha = 0.4)
            
    def change_theme(self):
        """Switch between light and dark themes."""
        
        style = ttk.Style()
        if self.theme_var.get() == "light":
            style.theme_use('sandstone')  # Light theme
        else:
            style.theme_use('superhero')  # Dark theme
            
        self.update_graph_theme()
        self.t2_canvas.draw_idle()
            
    def close_app(self):
        """Safely close the application"""
        
        plt.close('all')
        self.root.destroy()


if __name__ == "__main__":
    app = ttk.Window("Powderpy", themename="superhero", size=(1100,650),
                     resizable=(True,True))
    powderpy(app)
    app.mainloop()