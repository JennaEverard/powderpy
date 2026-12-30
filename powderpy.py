#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Dec 30 18:13:10 2024

@author: jennaeverard
"""

import tkinter as tk
from tkinter import filedialog
from tkinter import messagebox

import ttkbootstrap as ttk
from ttkbootstrap.constants import *

import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import (
    FigureCanvasTkAgg, NavigationToolbar2Tk)

from scipy.signal import find_peaks, savgol_filter
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
from scipy.special import expit

from collections import defaultdict

class powderpy:
    def __init__(self, root):
        self.root = root
        self.root.title("PowderPy")

        # Initialize variables
        self.data = None
        self.peak_scatter = None
        self.two_theta = None
        self.intensity = None
        self.experimental_dspacing = None
        self.experimental_relative = None
        self.experimental_two_theta = None
        self.intensity_corrected = None
        
        self.main_frame = ttk.Frame(root,padding = 10)
        self.main_frame.pack(fill=BOTH, expand=True)

        # Create header frame
        self.header_frame = ttk.Frame(self.main_frame, padding = 10)
        self.header_frame.pack(fill=X)
        
        # Header
        self.header = ttk.Label(master=self.header_frame, text="PowderPy")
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
        self.tab4 = ttk.Frame(self.notebook, padding = 10)
        
        self.notebook.add(self.tab1, text = "Background Correction")
        self.notebook.add(self.tab2, text = "Peak Detection")
        self.notebook.add(self.tab3, text = "Peak Identification")
        self.notebook.add(self.tab4, text = "Clay Peak Fits")
        
        self.create_tab1_layout()
        self.create_tab2_layout()
        self.create_tab3_layout()
        self.create_tab4_layout()
        
        self.root.protocol("WM_DELETE_WINDOW", self.close_app)
        
    def create_tab1_layout(self):
        self.t1_f1 = ttk.LabelFrame(self.tab1, text = "Experimental XRD: ")
        self.t1_f1.grid(row = 0, column = 0, columnspan = 3, sticky = "nsew", 
                        padx = 10, pady = 10)
        self.t1_f1.columnconfigure(0, weight=1)
        self.t1_f1.rowconfigure(0, weight=1)
        
        self.t1_f2 = ttk.LabelFrame(self.tab1, text = "File Manager: ")
        self.t1_f2.grid(row = 1, column = 0, sticky = "nsew", padx = 10, pady = 10)
        self.t1_f2.columnconfigure(1, weight=1)
        self.t1_b1 = ttk.Button(self.t1_f2, text = "Load CSV: ", command = self.load_t1_xrd_csv)
        self.t1_b1.grid(row = 0, column = 0, padx = 5, pady = 5)
        self.t1_file = ttk.Label(self.t1_f2, text = "< no file loaded >")
        self.t1_file.grid(row = 0, column = 1, padx = 5, pady = 5)
        self.t1_b2 = ttk.Button(self.t1_f2, text = "Save: ", command = self.load_t1_xrd_csv)
        self.t1_b2.grid(row = 1, column = 0, padx = 5, pady = 5)
        
        self.t1_f3 = ttk.LabelFrame(self.tab1, text = "Baseline: ")
        self.t1_f3.grid(row = 1, column = 1, sticky = "nsew", padx = 10, pady = 10)
        self.t1_f3.columnconfigure(1, weight=1)
        self.t1_lambda = tk.DoubleVar(value = 1e7)
        self.t1_i1_label = ttk.Label(self.t1_f3, text = "Baseline - Lambda: ")
        self.t1_i1_label.grid(row = 0, column = 0, padx = 5, pady = 5)
        self.t1_i1 = ttk.Entry(self.t1_f3, width = 15, textvariable = self.t1_lambda)
        self.t1_i1.grid(row = 0, column = 1, padx = 5, pady = 5 )
        self.t1_i1.bind("<Return>", self.on_tab1_enter)
        self.t1_i1.bind("<FocusOut>", self.on_tab1_enter)
        self.t1_p = tk.DoubleVar(value = 0.001)
        self.t1_i2_label = ttk.Label(self.t1_f3, text = "Baseline - p: ")
        self.t1_i2_label.grid(row = 1, column = 0, padx = 5, pady = 5)
        self.t1_i2 = ttk.Entry(self.t1_f3, width = 15, textvariable = self.t1_p)
        self.t1_i2.grid(row = 1, column = 1, padx = 5, pady = 5 )
        self.t1_i2.bind("<Return>", self.on_tab1_enter)
        self.t1_i2.bind("<FocusOut>", self.on_tab1_enter)
        
        self.t1_f4 = ttk.LabelFrame(self.tab1, text = "Smoothing: ")
        self.t1_f4.grid(row = 1, column = 2, sticky = "nsew", padx = 10, pady = 10)
        self.t1_f4.columnconfigure(1, weight=1)
        self.t1_win = tk.IntVar(value = 7)
        self.t1_i3_label = ttk.Label(self.t1_f4, text = "Smoothing - window: ")
        self.t1_i3_label.grid(row = 0, column = 0, padx = 5, pady = 5)
        self.t1_i3 = ttk.Entry(self.t1_f4, width = 15, textvariable = self.t1_win)
        self.t1_i3.grid(row = 0, column = 1, padx = 5, pady = 5 )
        self.t1_i3.bind("<Return>", self.on_tab1_enter)
        self.t1_i3.bind("<FocusOut>", self.on_tab1_enter)
        self.t1_order = tk.IntVar(value = 3)
        self.t1_i4_label = ttk.Label(self.t1_f4, text = "Smoothing - order: ")
        self.t1_i4_label.grid(row = 1, column = 0, padx = 5, pady = 5)
        self.t1_i4 = ttk.Entry(self.t1_f4, width = 15, textvariable = self.t1_order)
        self.t1_i4.grid(row = 1, column = 1, padx = 5, pady = 5 )
        self.t1_i4.bind("<Return>", self.on_tab1_enter)
        self.t1_i4.bind("<FocusOut>", self.on_tab1_enter)
        
        self.t1_fig = plt.Figure(figsize = (9,4), dpi = 100)
        self.t1_ax = self.t1_fig.add_subplot(111)
        
        self.t1_canvas = FigureCanvasTkAgg(self.t1_fig, master = self.t1_f1)
        self.t1_toolbar = NavigationToolbar2Tk(self.t1_canvas, self.t1_f1)
        self.t1_toolbar.pack(side = tk.BOTTOM, fill=tk.X, pady=0, ipady=0)
        self.t1_toolbar.update()
        self.t1_canvas_widget = self.t1_canvas.get_tk_widget()
        self.t1_canvas_widget.pack(side = tk.TOP, fill = tk.BOTH, expand = True)
        
        
        self.tab1.columnconfigure(0, weight=1)
        self.tab1.columnconfigure(1, weight=1)
        self.tab1.columnconfigure(2, weight=1)
        
        self.tab1.rowconfigure(0, weight=3)
        self.tab1.rowconfigure(1, weight=1)
        
        self.update_tab1_graph()
        
    def load_t1_xrd_csv(self):
        # Open file dialog to load CSV
        file_path = filedialog.askopenfilename(filetypes=[("CSV files", "*.csv")])
        name = file_path.split('/')
        name = name[-1]
        self.t1_file.config(text=f"< {name} >")
        if file_path:
            data = pd.read_csv(file_path)
            self.two_theta = data.iloc[:, 0].to_numpy(dtype=float)
            self.intensity = data.iloc[:, 1].to_numpy(dtype=float)
            self.update_tab1_graph()
            self.update_t2_graph()
            
    def on_tab1_enter(self, event = None):
        self.update_tab1_graph()
        if self.wavelength is not None:
            self.detect_peaks()
        else:
            self.update_t2_graph()
                
    def update_tab1_graph(self):
        
        self.t1_ax.clear()
        
        if self.two_theta is not None and self.intensity is not None:
            
            # plot
            self.t1_plot_rawdata = self.t1_ax.plot(self.two_theta, self.intensity, 
                                                   color = '#e85375', linewidth = 1)
            self.calc_baseline()
        
        self.t1_ax.set_xlabel("2θ (°)")
        self.t1_ax.set_ylabel("Intensity (au)")
        self.t1_ax.set_title("Experimental XRD Pattern")
        
        self.t1_ax.grid(True, linestyle = '--', alpha = 0.3)
        self.update_tab1graph_theme()
        
        self.t1_fig.tight_layout()
        self.t1_canvas.draw_idle()
        
    def update_tab1graph_theme(self):
        if self.theme_var.get() == "dark":
            bg_color = "#2b3e50"
            text_color = "white"
            grid_color = "#647586"
        else:
            bg_color = "white"
            text_color = "#343a40"
            grid_color = "#cccccc"
        
        self.t1_fig.patch.set_facecolor(bg_color)
        self.t1_ax.set_facecolor(bg_color)
        self.t1_ax.xaxis.label.set_color(text_color)
        self.t1_ax.yaxis.label.set_color(text_color)
        self.t1_ax.title.set_color(text_color)
        self.t1_ax.tick_params(axis = "both", colors = text_color)
        for spine in self.t1_ax.spines.values():
            spine.set_color(text_color)
        self.t1_ax.grid(True, color = grid_color, linestyle = "--", alpha = 0.4)
        
    def calc_baseline(self):
        corrected, baseline = self.baseline_correction(self.intensity)
        
        self.intensity_corrected = corrected
        
        self.t1_plot_rawdata[0].set_alpha(0.4)
        self.t1_plot_correcteddata = self.t1_ax.plot(self.two_theta, corrected + baseline, 
                                                     color = '#e85375', linewidth = 1)
        self.t1_plot_baseline = self.t1_ax.plot(self.two_theta, baseline, 
                                                color = 'mediumspringgreen', linewidth = 1,
                                                linestyle = '--')
        self.t1_canvas.draw_idle()
    
    def baseline_correction(self, y, niter=100):
        
        lam = self.t1_lambda.get()
        p = self.t1_p.get()
        smooth_window = self.t1_win.get()
        smooth_order = self.t1_order.get()
        
        # Asymmetric Lease Squares Baseline Correction
        # Based on Matlab code from Pratigya
    
        y = np.asarray(y, dtype=float)
        N = len(y)
    
        # Second-order difference matrix
        D = diags(
            [np.ones(N-2), -2*np.ones(N-2), np.ones(N-2)],
            [0, 1, 2],
            shape=(N-2, N),
            format="csc"
        )
    
        H = lam * (D.T @ D)
    
        # Initial weights
        w = np.ones(N)
    
        # Iterative asymmetric least squares
        for _ in range(niter):
    
            W = diags(w, 0, format="csc")
    
            baseline = spsolve(W + H, w * y)
    
            w = np.where(y > baseline, p, 1-p)
    
        # Subtract baseline
        corrected = y - baseline
    
        # Smooth corrected signal
        if smooth_window is not None:
            corrected = savgol_filter(
                corrected,
                window_length=smooth_window,
                polyorder=smooth_order
            )
    
        return corrected, baseline
            
    def create_tab2_layout(self):
        
        # --------------------------------------------------------------------------
        
        self.t2_f1 = ttk.LabelFrame(self.tab2, text = "Experimental XRD: ")
        self.t2_f1.grid(row = 0, column = 0, columnspan = 2, sticky = "nsew", 
                        padx = 10, pady = 10)
        
        self.t2_f2 = ttk.LabelFrame(self.tab2, text = "XRD Inputs: ")
        self.t2_f2.grid(row = 1, column = 0, sticky = "nsew", padx = 10, pady = 10)
        #self.t2_b1 = ttk.Button(self.t2_f2, text = "Load CSV: ", command = self.load_t2_xrd_csv)
        #self.t2_b1.grid(row = 0, column = 0, padx = 5, pady = 5)
        #self.t2_file = ttk.Label(self.t2_f2, text = "< no file loaded >")
        #self.t2_file.grid(row = 0, column = 1, padx = 5, pady = 5)
        self.wavelength = tk.StringVar()
        self.t2_i1_label = ttk.Label(self.t2_f2, text = "Wavelength (Å): ")
        self.t2_i1_label.grid(row = 0, column = 0, padx = 5, pady = 5)
        self.t2_i1 = ttk.Entry(self.t2_f2, width = 15, textvariable = self.wavelength)
        self.t2_i1.grid(row = 0, column = 1, padx = 5, pady = 5 )
        self.t2_i1.bind("<Return>", self.on_wavelength_enter)
        self.t2_i1.bind("<FocusOut>", self.on_wavelength_enter)
        self.prominence = tk.DoubleVar(value = 0.002)
        self.p_label = ttk.Label(self.t2_f2, text = "Prominence: 0.005")
        self.p_label.grid(row = 1, column = 0, padx = 5, pady = 5)
        self.p_slider = ttk.Scale(self.t2_f2, from_ = 0, to_ = 0.01, variable = self.prominence, 
                                  command = self.on_prominence_change)
        self.p_slider.grid(row = 1, column = 1, padx = 5, pady = 5, sticky = "ew")
        self.distance = tk.DoubleVar(value = 2)
        self.d_label = ttk.Label(self.t2_f2, text = "Distance: 2")
        self.d_label.grid(row = 2, column = 0, padx = 5, pady = 5)
        self.d_slider = ttk.Scale(self.t2_f2, from_ = 0, to_ = 20, variable = self.distance, 
                                  command = self.on_distance_change)
        self.d_slider.grid(row = 2, column = 1, padx = 5, pady = 5, sticky = "ew")
        self.t2_f2.grid_columnconfigure(1, weight = 1)
        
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
        
        self.t2_fig = plt.Figure(figsize = (9,4), dpi = 100)
        self.t2_ax = self.t2_fig.add_subplot(111)
        
        self.t2_canvas = FigureCanvasTkAgg(self.t2_fig, master = self.t2_f1)
        self.t2_toolbar = NavigationToolbar2Tk(self.t2_canvas, self.t2_f1)
        self.t2_toolbar.update()
        self.t2_toolbar.pack(side = tk.BOTTOM, fill = tk.X)
        self.t2_canvas_widget = self.t2_canvas.get_tk_widget()
        self.t2_canvas_widget.pack(side = tk.TOP, fill = tk.BOTH, expand = True)
        
        
        self.update_t2_graph()
            
    #def load_t2_xrd_csv(self):
        # Open file dialog to load CSV
        #file_path = filedialog.askopenfilename(filetypes=[("CSV files", "*.csv")])
        #name = file_path.split('/')
        #name = name[-1]
        #self.t2_file.config(text=f"< {name} >")
        #if file_path:
            #data = pd.read_csv(file_path)
            #self.two_theta = data.iloc[:, 0].to_numpy(dtype=float)
            #self.intensity = data.iloc[:, 1].to_numpy(dtype=float)
            #self.update_xrd_graph()
                
    def update_t2_graph(self):
        
        self.t2_ax.clear()
        self.peak_scatter = None
        
        if self.two_theta is not None and self.intensity_corrected is not None:
            
            # plot
            self.t2_ax.plot(self.two_theta, self.intensity_corrected, color = '#e85375', linewidth = 1)
        
        self.t2_ax.set_xlabel("2θ (°)")
        self.t2_ax.set_ylabel("Corrected Intensity (au)")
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
        
    def on_prominence_change(self, value):
        prominence = float(value)
        self.p_label.config(text=f"Prominence: {prominence:.3f}")
        self.detect_peaks()
        
    def on_distance_change(self, value):
        distance = int(round(float(value)))
        self.d_label.config(text=f"Distance: {distance}")
        self.detect_peaks()
        
    def on_wavelength_enter(self, event = None):
        self.detect_peaks()
        
    def detect_peaks(self):
        if self.two_theta is None or self.intensity_corrected is None:
            return
        
        if self.peak_scatter is not None:
            self.peak_scatter.remove()
            self.peak_scatter = None
        try:
            wavelength = float(self.wavelength.get())
            if wavelength <= 0:
                return
        except ValueError:
            return
        
        prominence = self.prominence.get()
        distance = max(1, int(round(self.distance.get())))
        
        min_prominence = prominence * np.max(self.intensity)
        peaks, properties = find_peaks(
            self.intensity_corrected,
            prominence=min_prominence,
            distance=distance
        )
        
        if len(peaks) == 0:
            for item in self.t2_table.get_children():
                self.t2_table.delete(item)
            return
        
        two_theta = self.two_theta[peaks]
        experimental_intensities = self.intensity_corrected[peaks]
        
        theta = np.radians(two_theta / 2)
        experimental_d = wavelength / (2 * np.sin(theta))
        experimental_relative = (
            experimental_intensities /
            np.max(experimental_intensities)
        ) * 100
        
        self.experimental_dspacing = experimental_d
        self.experimental_relative = experimental_relative
        self.experimental_twotheta = two_theta
        
        for item in self.t2_table.get_children():
            self.t2_table.delete(item)
            
        for two_theta, d_spacing in zip(two_theta, experimental_d):
            self.t2_table.insert("", "end", values = (f"{two_theta:.4f}", f"{d_spacing:.4f}"))
            
        self.peak_scatter = self.t2_ax.scatter(self.two_theta[peaks], self.intensity_corrected[peaks], 
                                               color = 'mediumspringgreen', s = 18)
        self.t2_canvas.draw_idle()
            
    def change_theme(self):
        """Switch between light and dark themes."""
        
        style = ttk.Style()
        if self.theme_var.get() == "light":
            style.theme_use('sandstone')  # Light theme
        else:
            style.theme_use('superhero')  # Dark theme
            
        self.update_graph_theme()
        self.update_tab1graph_theme()
        
        self.t1_canvas.draw_idle()
        self.t2_canvas.draw_idle()
            
    def close_app(self):
        """Safely close the application"""
        
        plt.close('all')
        self.root.destroy()
        
        
        
    # ADD CODE FOR TAB 3 LAYOUT HERE
    def create_tab3_layout(self):
        #self.match_tolerance = 0.05
        #self.strong_peak_threshold = 70
        
        self.t3_f1 = ttk.LabelFrame(self.tab3, text = "Generate Mineral Database: ")
        self.t3_f1.grid(row = 0, column = 0, sticky = "nsew", padx = 10, pady = 10)
        self.t3_f1.columnconfigure(1, weight=1)
        self.t3_b1 = ttk.Button(self.t3_f1, text = "Make JSON File", command = self.generate_mineral_dictionary)
        self.t3_b1.grid(row = 1, column = 0, padx = 5, pady = 5)
        
        self.t3_f2 = ttk.LabelFrame(self.tab3, text = "Peak Match Settings: ")
        self.t3_f2.grid(row = 1, column = 0, sticky = "nsew", padx = 10, pady = 10)
        self.t3_f2.columnconfigure(1, weight=1)
        self.match_tolerance = tk.DoubleVar(value = 0.05)
        self.t3_i1_label = ttk.Label(self.t3_f2, text = "Match Tolerance: ")
        self.t3_i1_label.grid(row = 0, column = 0, padx = 5, pady = 5)
        self.t3_i1 = ttk.Entry(self.t3_f2, width = 15, textvariable = self.match_tolerance)
        self.t3_i1.grid(row = 0, column = 1, padx = 5, pady = 5 )
        self.t3_i1.bind("<Return>", self.on_tab3_enter)
        self.t3_i1.bind("<FocusOut>", self.on_tab3_enter)
        self.strong_peak_threshold = tk.IntVar(value = 70)
        self.t3_i2_label = ttk.Label(self.t3_f2, text = "Strong Peak Threshold: ")
        self.t3_i2_label.grid(row = 1, column = 0, padx = 5, pady = 5)
        self.t3_i2 = ttk.Entry(self.t3_f2, width = 15, textvariable = self.strong_peak_threshold)
        self.t3_i2.grid(row = 1, column = 1, padx = 5, pady = 5 )
        self.t3_i2.bind("<Return>", self.on_tab3_enter)
        self.t3_i2.bind("<FocusOut>", self.on_tab3_enter)
        self.t3_b2 = ttk.Button(self.t3_f2, text = "Update Peak Matches", command = self.on_tab3_enter)
        self.t3_b2.grid(row = 2, column = 0, padx = 5, pady = 5)
        
        self.t3_f3 = ttk.LabelFrame(self.tab3, text = "Experimental Peak Matches")
        self.t3_f3.grid(row = 2, column = 0, columnspan = 2, sticky = "nsew", padx = 10, pady = 10)
        self.tab3.columnconfigure(0, weight = 1)
        self.tab3.columnconfigure(1, weight = 1)
        self.tab3.rowconfigure(2, weight = 1)
        self.t3_f3.columnconfigure(0, weight = 1)
        self.t3_f3.rowconfigure(0, weight = 1)
        
        cols = ("mineral", "ref_d", "ref_i", "coverage")
        self.t3_tree = ttk.Treeview(self.t3_f3, columns=cols, show="tree headings", height = 15)
        self.t3_tree.heading("#0", text = "Experimental Peak / Mineral Match")
        self.t3_tree.column("#0", width = 220, minwidth = 200, stretch = True)
        self.t3_tree.heading("mineral", text = "Mineral")
        self.t3_tree.column("mineral", width = 120, anchor = "w")
        self.t3_tree.heading("ref_d", text = "Ref d (Å)")
        self.t3_tree.column("ref_d", width = 80, anchor = "center")
        self.t3_tree.heading("ref_i", text = "Ref I (%)")
        self.t3_tree.column("ref_i", width = 50, anchor = "center")
        self.t3_tree.heading("coverage", text = "Strong Peaks")
        self.t3_tree.column("coverage", width = 80, anchor = "center")
        self.t3_tree.tag_configure("high_coverage", foreground = "green")
        self.t3_tree.tag_configure("medium_coverage", foreground = "orange")
        self.t3_tree.tag_configure("low_coverage", foreground = "red")
        
        self.t3_scrollbar = ttk.Scrollbar(self.t3_f3, orient="vertical", command = self.t3_tree.yview)
        self.t3_tree.configure(yscrollcommand = self.t3_scrollbar.set)
        self.t3_tree.grid(row = 0, column = 0, sticky = "nsew")
        self.t3_scrollbar.grid(row = 0, column = 1, sticky = "ns")
        
    def update_tab3_content(self):
        for item in self.t3_tree.get_children():
            self.t3_tree.delete(item)
            
        for exp_i, exp_d in enumerate(self.experimental_dspacing):
            exp_intensity = self.experimental_relative[exp_i]
            peak_id = self.t3_tree.insert("", "end", text=f"Peak {exp_i + 1} | "
                                                          f"d = {exp_d:.5f} Å | "
                                                          f"I = {exp_intensity:.2f}%",
                                          open = True)
            matches = self.peak_matches.get(exp_i, [])
            matches = matches[:10]
            
            for min_match in matches:
                coverage = min_match["coverage_percent"]
                if coverage >= 80:
                    tag = "high_coverage"
                elif coverage >= 50:
                    tag = "medium_coverage"
                else:
                    tag = "low_coverage"
                    
                self.t3_tree.insert(peak_id, "end", text = "", 
                                    values = (min_match["mineral"], 
                                              f"{min_match['ref_dspacing']:.5f}",
                                              f"{min_match['ref_intensity']:.2f}",
                                              (
                                                  f"{min_match['coverage_detected']}/"
                                                  f"{min_match['coverage_total']} "
                                                  f"({coverage:.1f}%)"
                                                  )
                                              ), tags = (tag, ))
            self.t3_tree.item(peak_id, open = True)
        
    def on_tab3_enter(self, event = None):
        if self.experimental_dspacing is None or len(self.experimental_dspacing) == 0:
            messagebox.showerror("No peaks detected yet")
        try:
            tolerance = self.match_tolerance.get()
            threshold = self.strong_peak_threshold.get()
            if tolerance < 0:
                raise ValueError
            if not 0 <= threshold <= 100:
                raise ValueError
                
        except (ValueError, tk.TclError):
            messagebox.showerror("Invalid Entry")
            return
        
        self.eval_minerals()
        self.update_tab3_content()
        return
    
    def generate_mineral_dictionary(self, event = None):
        MINERAL_FOLDER_PATH = 'mineral_reference_peaks/'
        DATABASE = defaultdict(list)
        PRECISION = 5
        MIN_INTENSITY = 5

        files = os.listdir(MINERAL_FOLDER_PATH)
        for file in files:
            mineral_name = (file.split('_'))[0]
            data = pd.read_csv(MINERAL_FOLDER_PATH + file)
            d = data['d']
            I = data['I']
            for i in range(0, len(d)):
                d_value = round(float(d[i]), PRECISION)

                if float(I[i]) >= MIN_INTENSITY:

                    entry = {
                        "mineral": mineral_name,
                        "relative_intensity": float(I[i])
                    }
                    DATABASE[d_value].append(entry)

        dictionary = dict(DATABASE)
        with open("mineral_dict.json", "w") as file:
            json.dump(dictionary, file, indent = 4)
    
    def eval_minerals(self):
        database_filename = "mineral_dict.json"
        
        # load database
        with open(database_filename, "r") as file:
            database = json.load(file) 
        mineral_database = defaultdict(list)
        for reference_d, mineral_list in database.items():
            reference_d = float(reference_d)
            for mineral in mineral_list:
                name = mineral["mineral"]
                intensity = float(mineral["relative_intensity"])
                mineral_database[name].append({
                    "d": reference_d,
                    "intensity": intensity
                })
           
        self.peak_matches = defaultdict(list)
        
        for mineral, reference in mineral_database.items():
            matched_ref, missing_ref, unexplained_exp = self.match_peaks(reference, self.experimental_dspacing)
            detected, total, coverage = self.strong_peaks_coverage(reference, matched_ref)
            
            for match in matched_ref:
                exp_i = match["exp_i"]
                
                self.peak_matches[exp_i].append({
                    "mineral": mineral,
                    "ref_dspacing": match["ref_dspacing"],
                    "ref_intensity": match["ref_intensity"],
                    "error": match["error"],
                    "coverage_detected": detected,
                    "coverage_total": total,
                    "coverage_percent": coverage
                })
                
        for exp_i in self.peak_matches:
            self.peak_matches[exp_i].sort(key=lambda m: m["error"])
            
        
        return
        
    def strong_peaks_coverage(self, reference, matched):
        
        strong_peaks_i = {i for i, ref in enumerate(reference)
                          if ref["intensity"] >= self.strong_peak_threshold.get()}
        matched_peaks_i = {match["ref_i"] for match in matched}
        
        detected = len(strong_peaks_i & matched_peaks_i)
        total = len(strong_peaks_i)
        
        if total == 0:
            return detected, total, 0.0
        
        coverage = 100 * detected / total
        
        return detected, total, coverage
        
    def match_peaks(self, reference, experimental_dspacing):
        
        candidates = []
        
        for ref_i, ref in enumerate(reference):
            for exp_i, exp_d in enumerate(experimental_dspacing):
                error = abs(ref['d'] - exp_d)
                if error <= self.match_tolerance.get():
                    candidates.append({
                        "ref_i": ref_i,
                        "exp_i": exp_i,
                        "ref_dspacing": ref["d"],
                        "exp_dspacing": exp_d,
                        "ref_intensity": ref["intensity"],
                        "exp_intensity": self.experimental_relative[exp_i],
                        "error": error
                    })
                    
        candidates.sort(key = lambda m: m["error"])
        
        matched_peaks = []
        
        used_reference = set()
        used_experimental = set()
        
        for candidate in candidates:
            ref_i = candidate["ref_i"]
            exp_i = candidate["exp_i"]
            
            if ref_i in used_reference or exp_i in used_experimental:
                continue
            
            matched_peaks.append(candidate)
            used_reference.add(ref_i)
            used_experimental.add(exp_i)
            
        missing_ref_peaks = [ref for i, ref in enumerate(reference) if i not in used_reference]
        unmatched_exp_peaks = [i for i in range(len(experimental_dspacing)) if i not in used_experimental]
        
        return matched_peaks, missing_ref_peaks, unmatched_exp_peaks
    
    
    
    
    def create_tab4_layout(self):
        
        self.t4_f1 = ttk.LabelFrame(self.tab4, text = "Experimental XRD: ")
        self.t4_f1.grid(row = 0, column = 0, sticky = "nsew", 
                        padx = 10, pady = 10)
        self.t4_f1.columnconfigure(0, weight=1)
        self.t4_f1.rowconfigure(0, weight=1)
        
        self.t4_f2 = ttk.LabelFrame(self.tab4, text = "Stats: ")
        self.t4_f2.grid(row = 0, column = 1, sticky = "nsew", 
                        padx = 10, pady = 10)
        self.t4_f2.columnconfigure(0, weight=1)
        self.t4_f2.rowconfigure(0, weight=1)
        
        self.t4_fig = plt.Figure(figsize = (4,4), dpi = 100)
        self.t4_ax = self.t4_fig.add_subplot(111)
        
        self.t4_canvas = FigureCanvasTkAgg(self.t4_fig, master = self.t4_f1)
        self.t4_toolbar = NavigationToolbar2Tk(self.t4_canvas, self.t4_f1)
        self.t4_toolbar.pack(side = tk.BOTTOM, fill=tk.X, pady=0, ipady=0)
        self.t4_toolbar.update()
        self.t4_canvas_widget = self.t4_canvas.get_tk_widget()
        self.t4_canvas_widget.pack(side = tk.TOP, fill = tk.BOTH, expand = True)
        
        self.tab4.columnconfigure(0, weight=1)
        self.tab4.columnconfigure(1, weight=1)
        self.tab4.rowconfigure(0, weight=1)


if __name__ == "__main__":
    app = ttk.Window("Powderpy", themename="superhero", size=(1100,750),
                     resizable=(False,False))
    powderpy(app)
    app.mainloop()
