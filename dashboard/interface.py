import customtkinter as ctk
from pathlib import Path
from datetime import datetime
import sys
import threading
import queue

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from recognition.live_monitor import run_live_monitor

from efa_statistics.tracker import (
    load_data,
    record_encounter,
    RARITIES
)

# Application theme
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

# Professional color palette
BG = "#101827"
SIDEBAR = "#141F30"
PANEL = "#1B293B"
PANEL_LIGHT = "#24354A"
TEXT = "#F1F5F9"
MUTED = "#94A3B8"
BLUE = "#4385D1"
GREEN = "#36B37E"

RARITY_COLORS = {
    "Silver": "#AEBBCB",
    "Blue": "#4299ED",
    "Legendary": "#E7B83D",
    "Mythical": "#A984DF",
    "Shiny": "#E58EB5",
    "Enraged": "#E56C6C"
}


class EleonAssistant(ctk.CTk):

    def __init__(self):
        super().__init__()

        self.title("Eleon Farming Assistant")
        self.geometry("1100x850")
        self.minsize(950, 750)
        self.configure(fg_color=BG)

        self.route = ctk.StringVar(value="Overgrown")
        self.selected_rarity = ctk.StringVar(value="Silver")

        # Session tracking
        self.session_active = False
        self.session_start = None
        self.session_elapsed = 0
        self.session_encounters = 0
        self.session_rare_plus = 0

        # Live monitoring state
        self.monitor_running = False
        self.monitor_stop_event = threading.Event()
        self.monitor_thread = None
        self.event_queue = queue.Queue()

        self.build_sidebar()
        self.build_main_content()
        self.refresh_dashboard()

    def build_sidebar(self):

        self.sidebar = ctk.CTkFrame(
            self,
            width=220,
            corner_radius=0,
            fg_color=SIDEBAR
        )
        self.sidebar.pack(side="left", fill="y")
        self.sidebar.pack_propagate(False)

        ctk.CTkLabel(
            self.sidebar,
            text="EFA",
            font=("Arial", 32, "bold"),
            text_color=TEXT
        ).pack(pady=(35, 0))

        ctk.CTkLabel(
            self.sidebar,
            text="ELEON FARMING ASSISTANT",
            font=("Arial", 10, "bold"),
            text_color=MUTED
        ).pack(pady=(0, 35))

        ctk.CTkLabel(
            self.sidebar,
            text="WORKSPACE",
            font=("Arial", 11, "bold"),
            text_color=MUTED
        ).pack(anchor="w", padx=22, pady=(5, 12))

        ctk.CTkLabel(
            self.sidebar,
            text="▣  Overview",
            font=("Arial", 15, "bold"),
            text_color=TEXT,
            fg_color=PANEL,
            corner_radius=8,
            anchor="w",
            padx=15,
            height=42
        ).pack(fill="x", padx=12)

        ctk.CTkLabel(
            self.sidebar,
            text="Encounter Analytics",
            font=("Arial", 12),
            text_color=MUTED
        ).pack(anchor="w", padx=25, pady=15)

        ctk.CTkLabel(
            self.sidebar,
            text="Route Statistics",
            font=("Arial", 12),
            text_color=MUTED
        ).pack(anchor="w", padx=25, pady=8)

        ctk.CTkLabel(
            self.sidebar,
            text="",
        ).pack(expand=True)

        ctk.CTkLabel(
            self.sidebar,
            text="EFA v0.2\nDevelopment Build",
            font=("Arial", 11),
            text_color=MUTED
        ).pack(pady=25)

    def build_main_content(self):

        self.main = ctk.CTkScrollableFrame(
            self,
            fg_color="transparent",
            corner_radius=0,
            scrollbar_button_color=BLUE,
            scrollbar_button_hover_color="#326AAE"
        )

        self.main.pack(
            side="left",
            fill="both",
            expand=True,
            padx=30,
            pady=25
        )

        # Page heading
        ctk.CTkLabel(
            self.main,
            text="Overview",
            font=("Arial", 29, "bold"),
            text_color=TEXT
        ).pack(anchor="w")

        ctk.CTkLabel(
            self.main,
            text="Monitor your Eleon encounters and farming statistics.",
            font=("Arial", 13),
            text_color=MUTED
        ).pack(anchor="w", pady=(3, 20))

                # Live monitoring panel
        monitor_frame = ctk.CTkFrame(
            self.main,
            fg_color=PANEL,
            corner_radius=12
        )
        monitor_frame.pack(fill="x", pady=(0, 15))

        ctk.CTkLabel(
            monitor_frame,
            text="LIVE MONITORING",
            font=("Arial", 12, "bold"),
            text_color=MUTED
        ).pack(anchor="w", padx=20, pady=(15, 5))

        self.monitor_status_label = ctk.CTkLabel(
            monitor_frame,
            text="STOPPED",
            font=("Arial", 20, "bold"),
            text_color=MUTED
        )
        self.monitor_status_label.pack(anchor="w", padx=20)

        self.monitor_event_label = ctk.CTkLabel(
            monitor_frame,
            text="No events detected yet.",
            font=("Arial", 12),
            text_color=MUTED
        )
        self.monitor_event_label.pack(
            anchor="w",
            padx=20,
            pady=(5, 0)
        )

        monitor_buttons = ctk.CTkFrame(
            monitor_frame,
            fg_color="transparent"
        )
        monitor_buttons.pack(
            fill="x",
            padx=20,
            pady=(12, 15)
        )

        self.start_monitor_button = ctk.CTkButton(
            monitor_buttons,
            text="START MONITORING",
            fg_color=GREEN,
            command=self.start_monitoring
        )
        self.start_monitor_button.pack(side="left", padx=(0, 10))

        self.stop_monitor_button = ctk.CTkButton(
            monitor_buttons,
            text="STOP MONITORING",
            fg_color="#B94B4B",
            command=self.stop_monitoring,
            state="disabled"
        )
        self.stop_monitor_button.pack(side="left")

        # Route selection
        route_frame = ctk.CTkFrame(
            self.main,
            fg_color="transparent"
        )
        route_frame.pack(fill="x", pady=5)

        ctk.CTkLabel(
            route_frame,
            text="Farming Route",
            font=("Arial", 14, "bold"),
            text_color=TEXT
        ).pack(side="left")

        self.route_menu = ctk.CTkSegmentedButton(
            route_frame,
            values=["Overgrown", "Bloombright"],
            variable=self.route,
            command=self.refresh_dashboard,
            selected_color=BLUE
        )
        self.route_menu.pack(side="right")

        # Historical statistics
        history_frame = ctk.CTkFrame(
            self.main,
            fg_color=PANEL,
            corner_radius=12
        )
        history_frame.pack(fill="x", pady=15)

        ctk.CTkLabel(
            history_frame,
            text="HISTORICAL FARMING RUNS",
            font=("Arial", 11, "bold"),
            text_color=MUTED
        ).pack(anchor="w", padx=20, pady=(15, 5))

        self.history_value = ctk.CTkLabel(
            history_frame,
            text="0",
            font=("Arial", 34, "bold"),
            text_color=TEXT
        )
        self.history_value.pack(anchor="w", padx=20)

        self.history_description = ctk.CTkLabel(
            history_frame,
            text="Previously recorded runs",
            font=("Arial", 11),
            text_color=MUTED
        )
        self.history_description.pack(
            anchor="w",
            padx=20,
            pady=(0, 15)
        )

        # Encounter statistics
        ctk.CTkLabel(
            self.main,
            text="Encounter Statistics",
            font=("Arial", 19, "bold"),
            text_color=TEXT
        ).pack(anchor="w", pady=(10, 12))

        self.stats_frame = ctk.CTkFrame(
            self.main,
            fg_color="transparent"
        )
        self.stats_frame.pack(fill="x")

        self.stat_labels = {}

        for rarity in RARITIES:

            card = ctk.CTkFrame(
                self.stats_frame,
                fg_color=PANEL,
                corner_radius=10
            )

            card.pack(
                side="left",
                fill="both",
                expand=True,
                padx=4
            )

            ctk.CTkLabel(
                card,
                text=rarity.upper(),
                font=("Arial", 10, "bold"),
                text_color=RARITY_COLORS[rarity]
            ).pack(pady=(18, 5))

            value = ctk.CTkLabel(
                card,
                text="0",
                font=("Arial", 27, "bold"),
                text_color=TEXT
            )
            value.pack(pady=(0, 18))

            self.stat_labels[rarity] = value

        # Manual encounter logger
        logger = ctk.CTkFrame(
            self.main,
            fg_color=PANEL,
            corner_radius=12
        )
        logger.pack(fill="x", pady=20)

        ctk.CTkLabel(
            logger,
            text="Manual Encounter Logger",
            font=("Arial", 17, "bold"),
            text_color=TEXT
        ).pack(anchor="w", padx=20, pady=(18, 10))

        controls = ctk.CTkFrame(
            logger,
            fg_color="transparent"
        )
        controls.pack(fill="x", padx=20, pady=(0, 18))

        self.rarity_menu = ctk.CTkOptionMenu(
            controls,
            values=RARITIES,
            variable=self.selected_rarity,
            fg_color=PANEL_LIGHT
        )
        self.rarity_menu.pack(side="left")

        ctk.CTkButton(
            controls,
            text="Record Encounter",
            command=self.add_encounter,
            fg_color=BLUE,
            hover_color="#326AAE",
            width=170
        ).pack(side="right")

        # Farming session tracker
        ctk.CTkLabel(
            self.main,
            text="Farming Session",
            font=("Arial", 19, "bold"),
            text_color=TEXT
        ).pack(anchor="w", pady=(10, 12))

        session_frame = ctk.CTkFrame(
            self.main,
            fg_color=PANEL,
            corner_radius=12
        )
        session_frame.pack(fill="x", pady=(0, 15))

        self.timer_label = ctk.CTkLabel(
            session_frame,
            text="00:00:00",
            font=("Arial", 32, "bold"),
            text_color=TEXT
        )
        self.timer_label.pack(pady=(15, 5))

        ctk.CTkLabel(
            session_frame,
            text="SESSION DURATION",
            font=("Arial", 10, "bold"),
            text_color=MUTED
        ).pack(pady=(0, 12))

        stats = ctk.CTkFrame(
            session_frame,
            fg_color="transparent"
        )
        stats.pack(fill="x", padx=20, pady=5)

        self.session_count_label = ctk.CTkLabel(
            stats,
            text="Encounters: 0",
            font=("Arial", 13, "bold"),
            text_color=TEXT
        )
        self.session_count_label.pack(side="left", expand=True)

        self.session_rare_label = ctk.CTkLabel(
            stats,
            text="Legendary+: 0",
            font=("Arial", 13, "bold"),
            text_color="#E7B83D"
        )
        self.session_rare_label.pack(side="left", expand=True)

        buttons = ctk.CTkFrame(
            session_frame,
            fg_color="transparent"
        )
        buttons.pack(pady=15)

        self.start_button = ctk.CTkButton(
            buttons,
            text="Start Session",
            command=self.start_session,
            fg_color=GREEN,
            hover_color="#25865D",
            width=150
        )
        self.start_button.pack(side="left", padx=5)

        self.end_button = ctk.CTkButton(
            buttons,
            text="End Session",
            command=self.end_session,
            fg_color="#B94B4B",
            hover_color="#963B3B",
            width=150,
            state="disabled"
        )
        self.end_button.pack(side="left", padx=5)

        # Recent encounter history
        ctk.CTkLabel(
            self.main,
            text="Recent Encounters",
            font=("Arial", 19, "bold"),
            text_color=TEXT
        ).pack(anchor="w", pady=(5, 10))

        self.history_frame = ctk.CTkScrollableFrame(
            self.main,
            fg_color=PANEL,
            corner_radius=12,
            height=180
        )
        self.history_frame.pack(fill="both", expand=True, pady=(0, 10))

        # Footer status
        self.status = ctk.CTkLabel(
            self.main,
            text="SYSTEM READY",
            font=("Arial", 11, "bold"),
            text_color=GREEN
        )
        self.status.pack(anchor="w", pady=5)

    def start_monitoring(self):
        if self.monitor_running:
            return

        self.monitor_stop_event = threading.Event()
        self.monitor_running = True

        self.monitor_status_label.configure(
            text="RUNNING",
            text_color=GREEN
        )

        self.start_monitor_button.configure(state="disabled")
        self.stop_monitor_button.configure(state="normal")

        self.monitor_thread = threading.Thread(
            target=self._monitor_worker,
            daemon=True
        )
        self.monitor_thread.start()
        self.after(500, self.process_monitor_events)

    def _monitor_worker(self):
        try:
            run_live_monitor(
                self.monitor_stop_event,
                event_callback=self.event_queue.put
            )
        except Exception as error:
            message = str(error)
            self.after(
                0,
                lambda msg=message: self._monitor_failed(msg)
            )
        else:
            self.after(0, self._monitor_finished)
    
    def process_monitor_events(self):
        while not self.event_queue.empty():
            try:
                metadata = self.event_queue.get_nowait()
                self.display_monitor_event(metadata)
            except queue.Empty:
                break

        if self.monitor_running or not self.event_queue.empty():
            self.after(500, self.process_monitor_events)
    
    def display_monitor_event(self, metadata):
        recognition = metadata.get("encounter_analysis") or {}
        rarity_analysis = recognition.get("rarity_analysis") or {}

        if recognition.get("detected"):
            rarity = rarity_analysis.get(
                "final_rarity",
                "UNKNOWN"
            )

            similarity = recognition.get(
                "peak_similarity",
                0.0
            )

            self.monitor_event_label.configure(
                text=(
                    f"Encounter detected | "
                    f"Rarity: {rarity} (provisional) | "
                    f"Match: {similarity:.2f}"
                ),
                text_color=GREEN
            )
        else:
            self.monitor_event_label.configure(
                text="Motion event saved | No encounter confirmed.",
                text_color=MUTED
            )

    def _monitor_finished(self):
        self.monitor_running = False

        self.monitor_status_label.configure(
            text="STOPPED",
            text_color=MUTED
        )

        self.start_monitor_button.configure(state="normal")
        self.stop_monitor_button.configure(state="disabled")

    def _monitor_failed(self, message):
        self._monitor_finished()

        self.monitor_status_label.configure(
            text="ERROR",
            text_color="#E56C6C"
        )

        print("Monitor error:", message)

    def stop_monitoring(self):
        if not self.monitor_running:
            return

        self.monitor_status_label.configure(
            text="STOPPING...",
            text_color="#E7B83D"
        )

        self.stop_monitor_button.configure(state="disabled")
        self.monitor_stop_event.set()

    def refresh_dashboard(self, _value=None):

        self.data = load_data()
        route = self.route.get()

        historical = self.data["historical_runs"][route]

        self.history_value.configure(
            text=str(historical)
        )

        for rarity in RARITIES:

            count = self.data["encounters"][route][rarity]

            self.stat_labels[rarity].configure(
                text=str(count)
            )

        self.status.configure(
            text=f"SYSTEM READY  |  {route.upper()}",
            text_color=GREEN
        )
        
        self.refresh_history()

    def add_encounter(self):

        route = self.route.get()
        rarity = self.selected_rarity.get()

        try:

            record_encounter(route, rarity)
            self.refresh_dashboard()

            if self.session_active:

                self.session_encounters += 1

                if rarity in ["Legendary", "Mythical", "Shiny"]:
                    self.session_rare_plus += 1

                self.session_count_label.configure(
                    text=f"Encounters: {self.session_encounters}"
                )

                self.session_rare_label.configure(
                    text=f"Legendary+: {self.session_rare_plus}"
                )

            self.status.configure(
                text=f"SUCCESS  |  {rarity.upper()} RECORDED",
                text_color=GREEN
            )
            


        except (ValueError, RuntimeError, OSError) as error:

            self.status.configure(
                text=f"ERROR  |  {error}",
                text_color="#F87171"
            )

    def refresh_history(self):

        # Clear the previous entries.
        for widget in self.history_frame.winfo_children():
            widget.destroy()

        history = self.data.get("history", [])

        if not history:
            ctk.CTkLabel(
                self.history_frame,
                text="No encounters recorded yet.",
                text_color=MUTED,
                font=("Arial", 12)
            ).pack(pady=20)

            return

        # Display newest encounters first.
        for entry in reversed(history[-50:]):

            row = ctk.CTkFrame(
                self.history_frame,
                fg_color=PANEL_LIGHT,
                corner_radius=8
            )
            row.pack(fill="x", padx=5, pady=4)

            route = entry.get("route", "Unknown")
            rarity = entry.get("rarity", "Unknown")
            timestamp = entry.get("timestamp", "")

            try:
                recorded_time = datetime.fromisoformat(timestamp)
                formatted_time = recorded_time.strftime(
                    "%b %d, %Y  |  %I:%M %p"
                )
            except ValueError:
                formatted_time = timestamp or "Unknown time"

            ctk.CTkLabel(
                row,
                text=route,
                font=("Arial", 12, "bold"),
                text_color=TEXT
            ).pack(side="left", padx=12, pady=12)

            ctk.CTkLabel(
                row,
                text=rarity,
                font=("Arial", 12, "bold"),
                text_color=RARITY_COLORS.get(rarity, TEXT)
            ).pack(side="left", padx=12)

            ctk.CTkLabel(
                row,
                text=formatted_time,
                font=("Arial", 11),
                text_color=MUTED
            ).pack(side="right", padx=12)

    def start_session(self):

        if self.session_active:
            return

        self.session_active = True
        self.session_start = datetime.now()
        self.session_elapsed = 0
        self.session_encounters = 0
        self.session_rare_plus = 0

        self.session_count_label.configure(
            text="Encounters: 0"
        )

        self.session_rare_label.configure(
            text="Legendary+: 0"
        )

        self.start_button.configure(state="disabled")
        self.end_button.configure(state="normal")

        self.status.configure(
            text="SESSION ACTIVE",
            text_color=GREEN
        )

        self.update_timer()

    def end_session(self):

        if not self.session_active:
            return

        self.session_elapsed = int(
            (datetime.now() - self.session_start).total_seconds()
        )

        self.session_active = False
        self.update_timer()

        self.start_button.configure(state="normal")
        self.end_button.configure(state="disabled")

        self.status.configure(
            text=(
                f"SESSION ENDED | "
                f"{self.session_encounters} ENCOUNTERS"
            ),
            text_color=MUTED
        )

    def update_timer(self):

        if self.session_active:
            self.session_elapsed = int(
                (datetime.now() - self.session_start).total_seconds()
            )

        hours = self.session_elapsed // 3600
        minutes = (self.session_elapsed % 3600) // 60
        seconds = self.session_elapsed % 60

        self.timer_label.configure(
            text=f"{hours:02}:{minutes:02}:{seconds:02}"
        )

        if self.session_active:
            self.after(1000, self.update_timer)

if __name__ == "__main__":

    app = EleonAssistant()
    app.mainloop()
