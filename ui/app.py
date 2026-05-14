import customtkinter as ctk
import cv2
import sys
from PIL import Image
from datetime import datetime
import config
from core.detector import DrowsinessLogic
from core.camera import VideoThread

# --- Configuration ---
ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")

class DashboardApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        
        # Window Setup
        self.title("Advanced Drowsiness Detection System")
        self.geometry("1100x650")
        try: self.iconbitmap("icon.ico")
        except: pass
        
        # Backend
        self.logic = DrowsinessLogic()
        self.thread = VideoThread(self.logic)
        
        # Layout Config
        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(0, weight=3) # Video Area
        self.grid_columnconfigure(1, weight=1) # Dashboard Area
        
        self._init_video_frame()
        self._init_dashboard()
        
        # Link Logger
        self.logic.set_log_callback(self.log_event)
        
        # Start Loop
        self.thread.start()
        self.update_gui()
        
    def _init_video_frame(self):
        self.video_frame = ctk.CTkFrame(self, corner_radius=0, fg_color="black")
        self.video_frame.grid(row=0, column=0, sticky="nsew", padx=10, pady=10)
        
        self.video_label = ctk.CTkLabel(self.video_frame, text="Initializing Camera...", font=("Roboto", 20))
        self.video_label.place(relx=0.5, rely=0.5, anchor="center")

    def _init_dashboard(self):
        self.dashboard_frame = ctk.CTkFrame(self, corner_radius=15)
        self.dashboard_frame.grid(row=0, column=1, sticky="nsew", padx=10, pady=10)
        self.dashboard_frame.grid_rowconfigure(3, weight=0) 
        self.dashboard_frame.grid_rowconfigure(5, weight=0)
        self.dashboard_frame.grid_rowconfigure(6, weight=1) # Log expands
        
        # --- 1. SYSTEM STATUS ---
        self.status_label = ctk.CTkLabel(self.dashboard_frame, text="SYSTEM STATUS", font=("Roboto", 20, "bold"))
        self.status_label.grid(row=0, column=0, pady=(20, 10), sticky="ew")
        
        self.status_indicator = ctk.CTkButton(self.dashboard_frame, text="initializing...", 
                                              state="disabled", 
                                              fg_color="gray", 
                                              height=50,
                                              font=("Roboto", 16, "bold"))
        self.status_indicator.grid(row=1, column=0, padx=20, pady=10, sticky="ew")
        
        self.fatigue_label = ctk.CTkLabel(self.dashboard_frame, text="Fatigue Score: 0%")
        self.fatigue_label.grid(row=2, column=0, sticky="w", padx=20)
        
        self.fatigue_bar = ctk.CTkProgressBar(self.dashboard_frame)
        self.fatigue_bar.grid(row=3, column=0, padx=20, pady=(0, 20), sticky="ew")
        self.fatigue_bar.set(0)
        
        # --- 2. CONTROLS ---
        self.control_frame = ctk.CTkFrame(self.dashboard_frame, fg_color="transparent")
        self.control_frame.grid(row=4, column=0, padx=10, pady=10, sticky="ew")
        
        self.btn_stop = ctk.CTkButton(self.control_frame, text="STOP SYSTEM", 
                                      fg_color=("#FF4444", "#CC0000"),
                                      command=self.stop_app)
        self.btn_stop.pack(side="left", expand=True, padx=5)
        
        self.btn_snap = ctk.CTkButton(self.control_frame, text="SNAPSHOT", 
                                      fg_color=("#4488FF", "#0055CC"),
                                      command=self.snapshot)
        self.btn_snap.pack(side="right", expand=True, padx=5)
        
        self.btn_cancel_sos = ctk.CTkButton(self.control_frame, text="CANCEL SOS", 
                                      fg_color="gray", state="disabled",
                                      command=self.cancel_sos_protocol)
        self.btn_cancel_sos.pack(side="right", expand=True, padx=5)
        
        # --- 3. TABS ---
        self.tabview = ctk.CTkTabview(self.dashboard_frame)
        self.tabview.grid(row=5, column=0, padx=10, pady=10, sticky="nsew")
        self.tabview.add("General")
        self.tabview.add("Developer")
        
        # Tab 1: General
        ctk.CTkLabel(self.tabview.tab("General"), text="Alarm Volume").pack(pady=5)
        self.slider_vol = ctk.CTkSlider(self.tabview.tab("General"), from_=0, to=1, command=self.update_logic_params)
        self.slider_vol.set(0.5)
        self.slider_vol.pack(pady=5, fill="x", padx=20)
        
        # Tab 2: Developer
        ctk.CTkLabel(self.tabview.tab("Developer"), text="EAR Threshold").pack(pady=2)
        self.slider_ear = ctk.CTkSlider(self.tabview.tab("Developer"), from_=0.15, to=0.30, 
                                        number_of_steps=15, command=self.update_logic_params)
        self.slider_ear.set(config.EAR_THRESHOLD)
        self.slider_ear.pack(pady=5, fill="x", padx=20)
        self.lbl_ear_val = ctk.CTkLabel(self.tabview.tab("Developer"), text=f"Value: {config.EAR_THRESHOLD}")
        self.lbl_ear_val.pack()
        
        self.chk_mesh_var = ctk.StringVar(value="off")
        self.chk_mesh = ctk.CTkCheckBox(self.tabview.tab("Developer"), text="Show Face Mesh", 
                                        variable=self.chk_mesh_var, onvalue="on", offvalue="off",
                                        command=self.update_logic_params)
        self.chk_mesh.pack(pady=5, anchor="w", padx=20)
        
        self.chk_axis_var = ctk.StringVar(value="off")
        self.chk_axis = ctk.CTkCheckBox(self.tabview.tab("Developer"), text="Show Head Axis", 
                                        variable=self.chk_axis_var, onvalue="on", offvalue="off", 
                                        command=self.update_logic_params)
        self.chk_axis.pack(pady=5, anchor="w", padx=20)
        
        # Detailed Stats
        self.lbl_stats = ctk.CTkLabel(self.tabview.tab("Developer"), text="FPS: 0\nEAR: 0.00\nMAR: 0.00", 
                                      justify="left", font=("Consolas", 12))
        self.lbl_stats.pack(pady=10, anchor="w", padx=20)

        # --- 4. EVENT LOG (System Terminal) ---
        self.log_label = ctk.CTkLabel(self.dashboard_frame, text="SYSTEM TERMINAL", font=("Roboto", 14, "bold"))
        self.log_label.grid(row=6, column=0, sticky="w", padx=20, pady=(10,0))

        self.console_log = ctk.CTkTextbox(self.dashboard_frame, height=100, font=("Consolas", 12), state="disabled")
        self.console_log.grid(row=7, column=0, padx=10, pady=(5,10), sticky="nsew")

    def log_event(self, message):
        timestamp = datetime.now().strftime("[%H:%M:%S]")
        full_msg = f"{timestamp} {message}\n"
        
        self.console_log.configure(state="normal")
        self.console_log.insert("end", full_msg)
        self.console_log.see("end")
        self.console_log.configure(state="disabled")

    def cancel_sos_protocol(self):
        self.logic.reset_sos()
        self.btn_cancel_sos.configure(fg_color="gray", state="disabled")

    def update_logic_params(self, _=None):
        # Callback for sliders/checkboxes
        ear_t = self.slider_ear.get()
        vol = self.slider_vol.get()
        mesh = (self.chk_mesh_var.get() == "on")
        axis = (self.chk_axis_var.get() == "on")
        
        self.logic.update_settings(ear_t, vol, mesh, axis)
        self.lbl_ear_val.configure(text=f"Value: {ear_t:.2f}")

    def snapshot(self):
        with self.thread.lock:
            frame = self.thread.latest_frame
            data = self.thread.latest_data
        
        if frame is not None and data:
            self.logic.save_hard_negative(frame, data.get("yolo_conf", 0), data.get("ear", 0))
            print("[GUI] Snapshot requested.")

    def stop_app(self):
        self.on_closing()

    def update_gui(self):
        # 1. Fetch Data
        frame = None
        data = {}
        with self.thread.lock:
            if self.thread.latest_frame is not None:
                frame = self.thread.latest_frame.copy()
            data = self.thread.latest_data.copy()
        
        # 2. Update Video
        if frame is not None:
            # Convert Opencv BGR to PIL RGB
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(frame)
            ctk_img = ctk.CTkImage(light_image=img, dark_image=img, size=(640, 480))
            self.video_label.configure(image=ctk_img, text="")
        
        # 3. Update Dashboard
        if data:
            # Status Color
            status_text = data.get("status", "System Idle")
            alarm_lvl = data.get("alarm_level", 0)
            
            if alarm_lvl == 0:
                self.status_indicator.configure(text=status_text, fg_color="green")
            elif alarm_lvl == 1:
                 # ATTENTION REQUIRED - AMBER
                 self.status_indicator.configure(text=status_text, fg_color="#FFBF00")
            elif alarm_lvl == 3: # SOS
                 self.status_indicator.configure(text=status_text, fg_color="red")
            else: # 2 Drowsy
                 self.status_indicator.configure(text=status_text, fg_color="red")
            
            # SOS Button State
            if data.get("sos_active", False):
                 self.btn_cancel_sos.configure(fg_color="red", state="normal")
            else:
                 if self.btn_cancel_sos.cget("state") == "normal":
                     self.btn_cancel_sos.configure(fg_color="gray", state="disabled")
            
            # Fatigue
            score = data.get("score", 0)
            self.fatigue_label.configure(text=f"Fatigue Score: {score}%")
            self.fatigue_bar.set(score / 100.0)
            
            # Dev Stats
            fps = data.get("fps", 0)
            ear = data.get("ear", 0)
            mar = data.get("mar", 0)
            self.lbl_stats.configure(text=f"FPS: {fps:.1f}\nEAR: {ear:.2f}\nMAR: {mar:.2f}")

        self.after(20, self.update_gui)

    def on_closing(self):
        self.thread.stop()
        self.logic.trigger_alarm(False)
        self.destroy()
        sys.exit()
