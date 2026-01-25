#!/usr/bin/env python3
"""
Real Test Launcher with Live AI Communications Log
Launches actual browser automation with real AI vision analysis
"""

import asyncio
import subprocess
import sys
import os
import time
import json
import threading
import tkinter as tk
from tkinter import scrolledtext
from datetime import datetime
from queue import Queue
import logging
import tempfile

class RealTimeLogWindow:
    """Real-time log window that captures actual test communications."""
    
    def __init__(self):
        self.window = None
        self.text_widget = None
        self.status_label = None
        self.running = False
        self.log_file = "real_test_communications.log"
    
    def create_window(self):
        """Create the real-time log window."""
        self.window = tk.Tk()
        self.window.title("🤖 REAL AI Communications - Live Test")
        self.window.geometry("950x750")
        self.window.configure(bg='#0d1117')
        
        # Position on right side
        self.window.update_idletasks()
        screen_width = self.window.winfo_screenwidth()
        self.window.geometry(f"950x750+{screen_width-970}+30")
        
        # Header
        header_frame = tk.Frame(self.window, bg='#161b22', height=65)
        header_frame.pack(fill='x', pady=5, padx=5)
        header_frame.pack_propagate(False)
        
        title_label = tk.Label(
            header_frame,
            text="🤖 REAL AI TEST COMMUNICATIONS",
            font=('Consolas', 15, 'bold'),
            bg='#161b22',
            fg='#58a6ff'
        )
        title_label.pack(side='left', padx=15, pady=18)
        
        self.status_label = tk.Label(
            header_frame,
            text="🟡 INITIALIZING REAL TEST...",
            font=('Consolas', 12, 'bold'),
            bg='#161b22',
            fg='#f1c40f'
        )
        self.status_label.pack(side='right', padx=15, pady=18)
        
        # Control buttons
        control_frame = tk.Frame(self.window, bg='#0d1117', height=40)
        control_frame.pack(fill='x', padx=8, pady=2)
        control_frame.pack_propagate(False)
        
        clear_btn = tk.Button(
            control_frame,
            text="🗑️ Clear",
            command=self.clear_log,
            bg='#21262d',
            fg='#f0f6fc',
            font=('Consolas', 9),
            relief='flat',
            padx=15
        )
        clear_btn.pack(side='left', padx=5, pady=5)
        
        save_btn = tk.Button(
            control_frame,
            text="💾 Save Log",
            command=self.save_log,
            bg='#21262d',
            fg='#f0f6fc',
            font=('Consolas', 9),
            relief='flat',
            padx=15
        )
        save_btn.pack(side='left', padx=5, pady=5)
        
        # Main log area
        log_frame = tk.Frame(self.window, bg='#0d1117')
        log_frame.pack(fill='both', expand=True, padx=8, pady=5)
        
        self.text_widget = scrolledtext.ScrolledText(
            log_frame,
            wrap=tk.WORD,
            font=('Consolas', 9),
            bg='#0d1117',
            fg='#f0f6fc',
            insertbackground='#f0f6fc',
            selectbackground='#264f78',
            relief='flat',
            borderwidth=2
        )
        self.text_widget.pack(fill='both', expand=True)
        
        self.setup_text_tags()
        
        # Welcome message
        self.add_log("🚀 REAL AI TEST COMMUNICATIONS MONITOR", "header")
        self.add_log(f"📅 Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", "info")
        self.add_log("🔥 This shows ACTUAL AI vision analysis and MCP communications", "warning")
        self.add_log("=" * 70, "separator")
        
        self.running = True
        return self.window
    
    def setup_text_tags(self):
        """Setup colored text formatting."""
        self.text_widget.tag_configure('header', foreground='#58a6ff', font=('Consolas', 11, 'bold'))
        self.text_widget.tag_configure('info', foreground='#e6edf3')
        self.text_widget.tag_configure('success', foreground='#3fb950')
        self.text_widget.tag_configure('warning', foreground='#f1c40f')
        self.text_widget.tag_configure('error', foreground='#f85149')
        self.text_widget.tag_configure('ai', foreground='#ff7b72', font=('Consolas', 9, 'bold'))
        self.text_widget.tag_configure('mcp', foreground='#a5a5f0', font=('Consolas', 9, 'bold'))
        self.text_widget.tag_configure('browser', foreground='#79c0ff')
        self.text_widget.tag_configure('coordinates', foreground='#ffa657', font=('Consolas', 9, 'bold'))
        self.text_widget.tag_configure('separator', foreground='#6e7681')
        self.text_widget.tag_configure('timestamp', foreground='#8b949e', font=('Consolas', 8))
    
    def add_log(self, message, tag='info'):
        """Add log message with timestamp."""
        if not self.text_widget or not self.running:
            return
        
        timestamp = datetime.now().strftime('%H:%M:%S.%f')[:-3]
        formatted_msg = f"[{timestamp}] {message}"
        
        self.text_widget.insert(tk.END, formatted_msg + '\n', tag)
        self.text_widget.see(tk.END)
        
        # Also write to file for real test monitoring
        try:
            with open(self.log_file, 'a', encoding='utf-8') as f:
                f.write(formatted_msg + '\n')
        except:
            pass
        
        # Limit buffer
        lines = int(self.text_widget.index('end-1c').split('.')[0])
        if lines > 1000:
            self.text_widget.delete('1.0', '100.0')
    
    def update_status(self, status, color='#f1c40f'):
        """Update status label."""
        if self.status_label and self.running:
            self.status_label.config(text=status, fg=color)
    
    def clear_log(self):
        """Clear the log display."""
        if self.text_widget:
            self.text_widget.delete('1.0', tk.END)
            self.add_log("🗑️ Log cleared by user", "info")
    
    def save_log(self):
        """Save current log to file."""
        try:
            content = self.text_widget.get('1.0', tk.END)
            filename = f"ai_communications_log_{int(time.time())}.txt"
            with open(filename, 'w', encoding='utf-8') as f:
                f.write(content)
            self.add_log(f"💾 Log saved to: {filename}", "success")
        except Exception as e:
            self.add_log(f"❌ Save failed: {str(e)}", "error")
    
    def monitor_real_test_output(self, process):
        """Monitor real test process output in real-time."""
        def read_output():
            try:
                while self.running and process.poll() is None:
                    line = process.stdout.readline()
                    if line:
                        line = line.strip()
                        
                        # Parse different types of output
                        if "🔧" in line or "Initialize" in line:
                            self.add_log(f"🔧 INIT: {line}", "info")
                        elif "🌐" in line or "Browser" in line or "navigate" in line.lower():
                            self.add_log(f"🌐 BROWSER: {line}", "browser")
                        elif "🧠" in line or "AI" in line or "vision" in line or "ollama" in line.lower():
                            self.add_log(f"🧠 AI: {line}", "ai")
                        elif "📡" in line or "MCP" in line or "server" in line.lower():
                            self.add_log(f"📡 MCP: {line}", "mcp")
                        elif "📍" in line or "coordinate" in line.lower():
                            self.add_log(f"📍 COORDS: {line}", "coordinates")
                        elif "✅" in line or "success" in line.lower():
                            self.add_log(f"✅ SUCCESS: {line}", "success")
                        elif "❌" in line or "error" in line.lower() or "failed" in line.lower():
                            self.add_log(f"❌ ERROR: {line}", "error")
                        elif "⚠️" in line or "warning" in line.lower():
                            self.add_log(f"⚠️ WARNING: {line}", "warning")
                        else:
                            self.add_log(f"📋 {line}", "info")
                        
                        # Update status based on content
                        if "DOM ready" in line or "ready state" in line:
                            self.update_status("🟢 ANALYZING PAGE...", '#3fb950')
                        elif "AI analyzing" in line:
                            self.update_status("🧠 AI VISION ACTIVE", '#ff7b72')
                        elif "clicking" in line.lower():
                            self.update_status("🖱️ EXECUTING CLICK", '#ffa657')
                        elif "completed" in line.lower():
                            self.update_status("✅ TEST COMPLETED", '#3fb950')
                
                # Process finished
                if process.poll() is not None:
                    exit_code = process.poll()
                    if exit_code == 0:
                        self.add_log("🎉 REAL TEST COMPLETED SUCCESSFULLY!", "success")
                        self.update_status("✅ COMPLETED", '#3fb950')
                    else:
                        self.add_log(f"❌ REAL TEST FAILED - Exit Code: {exit_code}", "error")
                        self.update_status("❌ FAILED", '#f85149')
                        
            except Exception as e:
                self.add_log(f"❌ Monitor error: {str(e)}", "error")
        
        monitor_thread = threading.Thread(target=read_output, daemon=True)
        monitor_thread.start()


def launch_real_test():
    """Launch the actual test with real AI communications."""
    
    print("🚀 LAUNCHING REAL AI TEST WITH LIVE COMMUNICATIONS")
    print("=" * 60)
    
    # Create log window immediately
    print("🖥️ Creating real-time AI communications window...")
    log_window = RealTimeLogWindow()
    root = log_window.create_window()
    
    # Start GUI in background thread
    def run_gui():
        try:
            root.mainloop()
        except:
            pass
    
    gui_thread = threading.Thread(target=run_gui, daemon=True)
    gui_thread.start()
    
    # Give GUI time to initialize
    time.sleep(1)
    
    print("✅ AI Communications window created and positioned!")
    print("🔥 Launching REAL test with actual browser automation...")
    
    # Launch the actual test process
    try:
        script_path = os.path.join(os.path.dirname(__file__), "auto_execute_test.py")
        
        if not os.path.exists(script_path):
            log_window.add_log("❌ Test script not found: auto_execute_test.py", "error")
            return {"success": False, "error": "Test script missing"}
        
        log_window.add_log("🚀 Launching REAL test process...", "info")
        log_window.update_status("🟡 STARTING REAL TEST...", '#f1c40f')
        
        # Start real test process
        process = subprocess.Popen(
            [sys.executable, script_path],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            universal_newlines=True,
            cwd=os.path.dirname(__file__)
        )
        
        log_window.add_log(f"✅ Real test process started - PID: {process.pid}", "success")
        log_window.add_log("📊 Monitoring actual AI communications...", "info")
        log_window.update_status("🟢 REAL TEST RUNNING", '#3fb950')
        
        # Start monitoring the real output
        log_window.monitor_real_test_output(process)
        
        print(f"✅ Real test launched successfully! PID: {process.pid}")
        print("📱 AI Communications window shows ACTUAL test progress")
        print("💬 Chat is now available while real test runs!")
        print("🔍 Watch the log window for real AI vision analysis")
        
        return {
            "success": True,
            "process_id": process.pid,
            "message": "Real test running with live AI communications",
            "log_window_active": True,
            "chat_available": True
        }
        
    except Exception as e:
        error_msg = f"Failed to launch real test: {str(e)}"
        log_window.add_log(f"❌ {error_msg}", "error")
        log_window.update_status("❌ LAUNCH FAILED", '#f85149')
        print(f"❌ {error_msg}")
        return {"success": False, "error": error_msg}


if __name__ == "__main__":
    result = launch_real_test()
    print(f"\n📋 Launch Result: {json.dumps(result, indent=2)}")
    
    print("\n🎯 Real test is now running!")
    print("💻 Browser should open automatically")
    print("🤖 AI Communications window shows live progress")
    print("💬 Continue chatting normally - test runs independently!")
    
    # Keep script alive briefly to show launch, then exit (test continues)
    time.sleep(5)
    print("\n✅ Launch script complete - real test continues running independently!")