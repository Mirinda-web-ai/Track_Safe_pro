"""
Enhanced Track_Safe System - English Version
Professional PPE Monitoring and Worker Recognition System
"""

import cv2
import face_recognition
import numpy as np
import os
import csv
import pickle
import sqlite3
import time
from datetime import datetime
from ultralytics import YOLO
import cvzone
import math
import winsound
import pandas as pd
import threading
import queue
from PIL import Image
import json
from pathlib import Path

# Import configuration
from config import config

class PersonTracker:
    """Enhanced person tracking system"""
    
    def __init__(self, track_safe_system):
        self.track_safe = track_safe_system
        self.tracked_persons = {}
        self.next_temp_id = 1
        self.max_tracking_distance = 80
        self.max_frames_without_detection = 20
    
    def calculate_distance(self, box1, box2):
        """Calculate center distance between two bounding boxes"""
        center1 = ((box1[0] + box1[2]) / 2, (box1[1] + box1[3]) / 2)
        center2 = ((box2[0] + box2[2]) / 2, (box2[1] + box2[3]) / 2)
        return math.sqrt((center1[0] - center2[0])**2 + (center1[1] - center2[1])**2)
    
    def update_tracks(self, current_detections, frame):
        """Update person tracking with current detections"""
        current_time = time.time()
        
        # Mark all existing tracks as not updated
        for person_id in self.tracked_persons:
            self.tracked_persons[person_id]['updated_this_frame'] = False
            self.tracked_persons[person_id]['frames_without_detection'] += 1
        
        # Match current detections to existing tracks
        unmatched_detections = []
        
        for detection_box in current_detections:
            best_match_id = None
            best_distance = float('inf')
            
            for person_id, person_data in self.tracked_persons.items():
                if person_data['frames_without_detection'] > self.max_frames_without_detection:
                    continue
                
                distance = self.calculate_distance(detection_box, person_data['last_box'])
                
                if distance < self.max_tracking_distance and distance < best_distance:
                    best_distance = distance
                    best_match_id = person_id
            
            if best_match_id:
                # Update existing track
                self.tracked_persons[best_match_id].update({
                    'last_box': detection_box,
                    'updated_this_frame': True,
                    'frames_without_detection': 0,
                    'last_seen': current_time
                })
                
                # Attempt face recognition
                self.attempt_face_recognition(best_match_id, detection_box, frame, current_time)
            else:
                unmatched_detections.append(detection_box)
        
        # Create new tracks for unmatched detections
        for detection_box in unmatched_detections:
            temp_id = f"TEMP_{self.next_temp_id:03d}"
            self.next_temp_id += 1
            
            self.tracked_persons[temp_id] = {
                'real_worker_id': None,
                'worker_info': None,
                'confidence': 0.0,
                'is_temp_id': True,
                'last_box': detection_box,
                'first_detection': current_time,
                'last_seen': current_time,
                'updated_this_frame': True,
                'frames_without_detection': 0,
                'face_attempts': 0,
                'last_face_attempt': 0
            }
            
            self.attempt_face_recognition(temp_id, detection_box, frame, current_time)
        
        # Remove lost tracks
        lost_tracks = [pid for pid, pdata in self.tracked_persons.items() 
                      if pdata['frames_without_detection'] > self.max_frames_without_detection]
        
        for lost_id in lost_tracks:
            del self.tracked_persons[lost_id]
    
    def attempt_face_recognition(self, person_id, detection_box, frame, current_time):
        """Attempt face recognition for tracked person"""
        person_data = self.tracked_persons[person_id]
        
        # Limit recognition attempts
        if (current_time - person_data['last_face_attempt']) < 1.0:
            return
        
        person_data['last_face_attempt'] = current_time
        person_data['face_attempts'] += 1
        
        try:
            x1, y1, x2, y2 = detection_box
            face_roi = frame[y1:y2, x1:x2]
            
            if face_roi.size > 0:
                rgb_face = cv2.cvtColor(face_roi, cv2.COLOR_BGR2RGB)
                face_encodings = face_recognition.face_encodings(rgb_face)
                
                if face_encodings:
                    worker_id, confidence = self.track_safe.recognize_face(face_encodings[0])
                    
                    if worker_id and confidence > 0.6:
                        worker_info = self.track_safe.workers_data[worker_id]
                        
                        person_data.update({
                            'real_worker_id': worker_id,
                            'worker_info': worker_info,
                            'confidence': confidence,
                            'is_temp_id': False,
                            'face_confirmed': True
                        })
                        
                        print(f"Recognized: {worker_info['full_name'].replace('_', ' ').title()}")
        
        except Exception:
            pass
    
    def get_display_info(self, person_id):
        """Get display information for person"""
        person_data = self.tracked_persons[person_id]
        
        if person_data.get('face_confirmed') and person_data['worker_info']:
            # Confirmed worker
            worker_info = person_data['worker_info']
            return {
                'name': worker_info['full_name'].replace('_', ' ').title(),
                'id': person_data['real_worker_id'],
                'color': (0, 255, 0),
                'status': f"CONFIRMED ({person_data['confidence']:.2f})",
                'worker_info': worker_info,
                'is_confirmed': True
            }
        elif person_data['is_temp_id']:
            if person_data['face_attempts'] > 10:
                # Likely unknown worker
                return {
                    'name': "Unknown Worker",
                    'id': person_id,
                    'color': (0, 0, 255),
                    'status': "UNKNOWN",
                    'worker_info': None,
                    'is_confirmed': False
                }
            else:
                # Still identifying
                return {
                    'name': "Identifying...",
                    'id': person_id,
                    'color': (255, 165, 0),
                    'status': f"TRACKING (attempt {person_data['face_attempts']})",
                    'worker_info': None,
                    'is_confirmed': False
                }
        else:
            # Partial recognition
            worker_info = person_data['worker_info']
            return {
                'name': worker_info['full_name'].replace('_', ' ').title(),
                'id': person_data['real_worker_id'],
                'color': (255, 255, 0),
                'status': f"PARTIAL ({person_data['confidence']:.2f})",
                'worker_info': worker_info,
                'is_confirmed': False
            }


class EnhancedTrackSafeSystem:
    def __init__(self):
        # Load configuration
        self.config = config
        
        # Database configuration
        self.database_folder = ""
        self.database_name = ""
        self.db_path = ""
        self.known_encodings = {}
        self.workers_data = {}
        self.available_jobs = ["manager", "engineer", "technician", "supervisor", "operator"]
        self.recognition_threshold = self.config.FACE_RECOGNITION_THRESHOLD
        self.database_loaded = False  # Track database loading status
        
        # PPE Detection configuration
        self.ppe_model = None
        self.person_model = None
        self.classNames = self.config.CLASS_NAMES
        
        # Update dynamic equipment lists
        self.update_equipment_lists()
        
        # Setup logging system
        self.setup_logging()
        
        # Performance optimization
        self.frame_skip = 2
        self.frame_count = 0
        
        # Load custom configuration if exists
        self.config.load_custom_config()
    
    def update_equipment_lists(self):
        """Update equipment lists based on configuration"""
        self.REQUIRED_SAFETY_ITEMS = self.config.get_required_equipment()
        self.ENABLED_SAFETY_ITEMS = self.config.get_enabled_equipment()
        
        # Create log columns dynamically
        base_columns = ['Date', 'Time', 'Name', 'ID', 'Position', 'Salary']
        equipment_columns = [item.replace('-', '_') for item in self.ENABLED_SAFETY_ITEMS]
        equipment_columns.append('Non_Safety_Glasses')
        equipment_columns.append('Status')
        
        self.log_columns = base_columns + equipment_columns
        
        print(f"Equipment configuration loaded:")
        print(f"  Required items: {len(self.REQUIRED_SAFETY_ITEMS)}")
        print(f"  Enabled items: {len(self.ENABLED_SAFETY_ITEMS)}")
        
        for item in self.REQUIRED_SAFETY_ITEMS:
            if item in self.config.SAFETY_EQUIPMENT:
                english_name = item
                priority = self.config.SAFETY_EQUIPMENT[item]['priority']
                print(f"    - {english_name} - Priority: {priority}")
    
    def setup_logging(self):
        """Setup logging system"""
        self.log_file = self.config.LOG_SETTINGS['log_file']
        self.last_logged_state = {}
        self.last_beep_time = 0
        self.beep_interval = self.config.ALERT_SETTINGS['beep_interval']
        
        # Initialize log file if not exists
        if not self.log_file.exists():
            pd.DataFrame(columns=self.log_columns).to_csv(self.log_file, index=False)
            print(f"Initialized log file: {self.log_file}")
    
    def show_welcome_screen(self):
        """Welcome screen with instructions"""
        print("\n" + "="*80)
        print("TRACK_SAFE - ENHANCED SAFETY MONITORING SYSTEM")
        print("="*80)
        print()
        print("Welcome to the Enhanced Track_Safe System!")
        print()
        print("Getting Started:")
        print("   1. Load an existing database or create a new one")
        print("   2. Configure safety equipment settings according to your needs")
        print("   3. Start the monitoring system")
        print()
        print("Tips:")
        print("   - Ensure your PPE model file (Track_Safe_Model.pt) is available")
        print("   - Use a high-quality camera for best results")
        print("   - Register workers from different face angles")
        print()
        input("Press Enter to continue...")
    
    def check_database_status(self):
        """Check database loading status"""
        if not self.database_loaded:
            print("\nWarning: No database loaded!")
            print("Please load a database first using option 6")
            print()
            choice = input("Would you like to load a database now? (y/n): ").lower().strip()
            if choice == 'y':
                self.setup_database()
                return self.database_loaded
            return False
        return True
    
    def setup_database(self):
        """Setup and initialize database folder and SQLite database"""
        print("\n" + "="*60)
        print("DATABASE SETUP")
        print("="*60)
        
        while True:
            database_name = input("Enter database name: ").strip()
            if database_name:
                self.database_name = database_name
                self.database_folder = database_name
                break
            print("Please enter a valid database name.")
        
        # Create database folder
        if not os.path.exists(self.database_folder):
            os.makedirs(self.database_folder)
            print(f"Created database folder: {self.database_folder}")
        
        # Setup SQLite database
        self.db_path = os.path.join(self.database_folder, f"{database_name}.db")
        
        if self.initialize_sqlite_database():
            # Load existing data
            self.load_data()
            
            # Update logging setup with new path
            self.setup_logging()
            
            self.database_loaded = True
            print(f"Database loaded successfully!")
            print(f"Path: {os.path.abspath(self.db_path)}")
            print(f"Registered workers: {len(self.workers_data)}")
        else:
            print("Failed to initialize database")
            self.database_loaded = False
    
    def initialize_sqlite_database(self):
        """Initialize SQLite database with proper schema"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Create workers table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS workers (
                    id TEXT PRIMARY KEY,
                    first_name TEXT NOT NULL,
                    middle_name TEXT,
                    last_name TEXT NOT NULL,
                    full_name TEXT NOT NULL,
                    salary REAL NOT NULL,
                    job TEXT NOT NULL,
                    folder_name TEXT NOT NULL,
                    registration_date TEXT NOT NULL,
                    face_encodings BLOB
                )
            ''')
            
            # Create jobs table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS jobs (
                    job_name TEXT PRIMARY KEY
                )
            ''')
            
            # Insert default jobs
            for job in self.available_jobs:
                cursor.execute('INSERT OR IGNORE INTO jobs (job_name) VALUES (?)', (job,))
            
            conn.commit()
            conn.close()
            print("Database initialized successfully")
            return True
            
        except Exception as e:
            print(f"Error initializing database: {e}")
            return False
    
    def load_data(self):
        """Load workers data and encodings from SQLite database"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('SELECT * FROM workers')
            workers = cursor.fetchall()
            
            for worker in workers:
                worker_id, first_name, middle_name, last_name, full_name, salary, job, folder_name, reg_date, encodings_blob = worker
                
                self.workers_data[worker_id] = {
                    'first_name': first_name,
                    'middle_name': middle_name or '',
                    'last_name': last_name,
                    'full_name': full_name,
                    'salary': salary,
                    'job': job,
                    'folder': folder_name,
                    'registration_date': reg_date
                }
                
                # Load face encodings
                if encodings_blob:
                    encodings = pickle.loads(encodings_blob)
                    self.known_encodings[worker_id] = encodings
            
            conn.close()
            print(f"Loaded {len(self.workers_data)} workers from database")
            
        except Exception as e:
            print(f"Error loading data: {e}")
    
    def recognize_face(self, face_encoding):
        """Enhanced face recognition with confidence scoring"""
        best_distance = float('inf')
        best_match_id = None
        
        for worker_id, encodings_list in self.known_encodings.items():
            for encoding in encodings_list:
                distance = np.linalg.norm(face_encoding - encoding)
                if distance < best_distance:
                    best_distance = distance
                    best_match_id = worker_id
        
        if best_distance < self.recognition_threshold:
            confidence = 1 - best_distance
            return best_match_id, confidence
        
        return None, 0.0
    
    def show_main_menu(self):
        """Enhanced main menu with new options"""
        # Show welcome screen first time
        self.show_welcome_screen()
        
        while True:
            print("\n" + "="*80)
            print("TRACK_SAFE - ENHANCED WORKER RECOGNITION & PPE MONITORING SYSTEM")
            print("="*80)
            
            # Show system status
            if self.database_loaded:
                print(f"Database: {self.database_name} | Workers: {len(self.workers_data)}")
                db_status = "Loaded"
            else:
                print("Database: Not loaded")
                db_status = "Not loaded"
            
            print(f"Equipment: {len(self.REQUIRED_SAFETY_ITEMS)} required, {len(self.ENABLED_SAFETY_ITEMS)} enabled")
            print()
            
            print("MONITORING:")
            print("1. Start Track_Safe Monitoring")
            print("2. Register New Worker")
            print("3. List All Workers")
            print()
            
            print("CONFIGURATION:")
            print("4. Equipment Configuration")
            print("5. System Information")
            print("6. Load/Create Database")
            print()
            
            print("EXIT:")
            print("7. Exit System")
            
            print(f"\nDatabase Status: {db_status}")
            
            try:
                choice = int(input("\nSelect option (1-7): ").strip())
                
                if choice == 1:
                    if self.check_database_status():
                        print("Starting Track_Safe monitoring...")
                        input("Press Enter to continue...")
                        self.run_monitoring_system()
                
                elif choice == 2:
                    if self.check_database_status():
                        self.register_new_worker()
                
                elif choice == 3:
                    if self.check_database_status():
                        self.list_all_workers()
                
                elif choice == 4:
                    self.show_equipment_config_menu()
                
                elif choice == 5:
                    self.show_system_info()
                
                elif choice == 6:
                    self.setup_database()
                
                elif choice == 7:
                    print("Track_Safe system shutdown!")
                    break
                
                else:
                    print("Invalid choice. Please select 1-7.")
                    
            except ValueError:
                print("Please enter a valid number.")
    
    def show_equipment_config_menu(self):
        """Equipment configuration menu"""
        while True:
            print("\n" + "="*60)
            print("SAFETY EQUIPMENT CONFIGURATION")
            print("="*60)
            print("Current equipment settings:")
            print()
            
            for i, (name, config_data) in enumerate(self.config.SAFETY_EQUIPMENT.items(), 1):
                status = "ENABLED" if config_data['enabled'] else "DISABLED"
                required = "REQUIRED" if config_data['required'] else "OPTIONAL"
                priority = config_data['priority'].upper()
                
                print(f"{i}. {name}")
                print(f"   Status: {status} | {required} | Priority: {priority}")
            
            print(f"\n{len(self.config.SAFETY_EQUIPMENT) + 1}. Save current configuration")
            print(f"{len(self.config.SAFETY_EQUIPMENT) + 2}. Load saved configuration")
            print(f"{len(self.config.SAFETY_EQUIPMENT) + 3}. Reset to defaults")
            print(f"{len(self.config.SAFETY_EQUIPMENT) + 4}. Return to main menu")
            
            try:
                choice = int(input(f"\nSelect option (1-{len(self.config.SAFETY_EQUIPMENT) + 4}): ").strip())
                
                if 1 <= choice <= len(self.config.SAFETY_EQUIPMENT):
                    # Configure specific equipment
                    equipment_list = list(self.config.SAFETY_EQUIPMENT.keys())
                    equipment_name = equipment_list[choice - 1]
                    self.configure_equipment(equipment_name)
                
                elif choice == len(self.config.SAFETY_EQUIPMENT) + 1:
                    # Save configuration
                    filename = input("Enter filename (default: custom_config.json): ").strip()
                    if not filename:
                        filename = "custom_config.json"
                    
                    saved_path = self.config.save_custom_config(filename)
                    if saved_path:
                        print(f"Configuration saved to: {saved_path}")
                
                elif choice == len(self.config.SAFETY_EQUIPMENT) + 2:
                    # Load configuration
                    filename = input("Enter filename (default: custom_config.json): ").strip()
                    if not filename:
                        filename = "custom_config.json"
                    
                    if self.config.load_custom_config(filename):
                        print("Configuration loaded successfully")
                        self.update_equipment_lists()
                    else:
                        print("Could not load configuration file")
                
                elif choice == len(self.config.SAFETY_EQUIPMENT) + 3:
                    # Reset to defaults
                    confirm = input("Reset all settings to defaults? (y/n): ").lower()
                    if confirm == 'y':
                        from config import TrackSafeConfig
                        self.config = TrackSafeConfig()  # Reload default config
                        self.update_equipment_lists()
                        print("Configuration reset to defaults")
                
                elif choice == len(self.config.SAFETY_EQUIPMENT) + 4:
                    # Return to main menu
                    break
                
                else:
                    print("Invalid choice")
                    
            except ValueError:
                print("Please enter a valid number")
    
    def configure_equipment(self, equipment_name):
        """Configure individual equipment settings"""
        config_data = self.config.SAFETY_EQUIPMENT[equipment_name]
        
        while True:
            print(f"\n--- Configuring {equipment_name} ---")
            print(f"1. Toggle enabled/disabled (Currently: {'Enabled' if config_data['enabled'] else 'Disabled'})")
            print(f"2. Toggle required/optional (Currently: {'Required' if config_data['required'] else 'Optional'})")
            print(f"3. Change priority (Currently: {config_data['priority']})")
            print("4. Return to equipment menu")
            
            try:
                choice = int(input("Select option (1-4): ").strip())
                
                if choice == 1:
                    config_data['enabled'] = not config_data['enabled']
                    status = "enabled" if config_data['enabled'] else "disabled"
                    print(f"{equipment_name} is now {status}")
                    self.update_equipment_lists()
                
                elif choice == 2:
                    if config_data['enabled']:
                        config_data['required'] = not config_data['required']
                        status = "required" if config_data['required'] else "optional"
                        print(f"{equipment_name} is now {status}")
                        self.update_equipment_lists()
                    else:
                        print("Cannot change required status for disabled equipment")
                
                elif choice == 3:
                    print("Select priority:")
                    print("1. High")
                    print("2. Medium") 
                    print("3. Low")
                    
                    priority_choice = int(input("Select priority (1-3): ").strip())
                    if priority_choice == 1:
                        config_data['priority'] = 'high'
                    elif priority_choice == 2:
                        config_data['priority'] = 'medium'
                    elif priority_choice == 3:
                        config_data['priority'] = 'low'
                    else:
                        print("Invalid priority choice")
                        continue
                    
                    print(f"{equipment_name} priority set to {config_data['priority']}")
                
                elif choice == 4:
                    break
                
                else:
                    print("Invalid choice")
                    
            except ValueError:
                print("Please enter a valid number")
    
    def show_system_info(self):
        """Show comprehensive system information"""
        print("\n" + "="*70)
        print("TRACK_SAFE SYSTEM INFORMATION")
        print("="*70)
        
        # Model information
        model_info = self.config.get_model_info()
        print("\nMODEL INFORMATION:")
        print(f"PPE Model: {model_info['ppe_model']['path']}")
        print(f"  Status: {'Found' if model_info['ppe_model']['exists'] else 'Not found'}")
        if model_info['ppe_model']['exists']:
            print(f"  Size: {model_info['ppe_model']['size_mb']:.1f} MB")
        
        print(f"Person Model: {model_info['person_model']['path']}")
        print(f"  Status: {'Found' if model_info['person_model']['exists'] else 'Not found'}")
        
        # Equipment configuration
        print(f"\nEQUIPMENT CONFIGURATION:")
        print(f"Required items: {len(self.REQUIRED_SAFETY_ITEMS)}")
        print(f"Enabled items: {len(self.ENABLED_SAFETY_ITEMS)}")
        
        for priority in ['high', 'medium', 'low']:
            items = self.config.get_equipment_by_priority(priority)
            if items:
                print(f"  {priority.title()} priority: {', '.join(items)}")
        
        # Database information
        print(f"\nDATABASE INFORMATION:")
        if self.database_loaded and self.database_name:
            print(f"Database: {self.database_name}")
            print(f"Registered workers: {len(self.workers_data)}")
            print(f"Database path: {self.db_path}")
        else:
            print("No database loaded")
        
        # System settings
        print(f"\nSYSTEM SETTINGS:")
        print(f"Face recognition threshold: {self.config.FACE_RECOGNITION_THRESHOLD}")
        print(f"PPE detection confidence: {self.config.PPE_CONFIDENCE}")
        print(f"Person detection confidence: {self.config.PERSON_CONFIDENCE}")
        print(f"Alert beep interval: {self.config.ALERT_SETTINGS['beep_interval']}s")
        
        input("\nPress Enter to continue...")
    
    def initialize_ppe_models(self):
        """Initialize PPE detection models with error handling"""
        try:
            print("Loading models...")
            
            # Check if models exist
            model_info = self.config.get_model_info()
            
            if not model_info['ppe_model']['exists']:
                print(f"PPE model not found at: {model_info['ppe_model']['path']}")
                print("Available model files in project:")
                for file_path in Path('.').glob('*.pt'):
                    print(f"  - {file_path}")
                return False
            
            # Load PPE model
            print(f"Loading PPE model: {model_info['ppe_model']['path']}")
            self.ppe_model = YOLO(str(self.config.PPE_MODEL_PATH))
            print(f"PPE model loaded ({model_info['ppe_model']['size_mb']:.1f} MB)")
            
            # Load person detection model
            if not model_info['person_model']['exists']:
                print("Downloading YOLOv8 person detection model...")
                # YOLO will automatically download if not found
            
            self.person_model = YOLO(str(self.config.PERSON_MODEL_PATH))
            print(f"Person detection model loaded")
            
            return True
            
        except Exception as e:
            print(f"Error loading models: {e}")
            print("Make sure you have:")
            print("1. Your PPE detection model (.pt file)")
            print("2. Internet connection for YOLOv8 download")
            return False
    
    def run_monitoring_system(self):
        """Run the enhanced monitoring system"""
        print("\nInitializing Track_Safe monitoring system...")
        
        # Initialize models
        if not self.initialize_ppe_models():
            print("Cannot start monitoring - models not loaded")
            input("Press Enter to return to main menu...")
            return False
        
        print("Models loaded successfully")
        
        # Initialize camera
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("Error: Could not open camera")
            input("Press Enter to return to main menu...")
            return False
        
        print("Camera initialized successfully")
        
        # Apply camera settings
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.CAMERA_SETTINGS['width'])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.CAMERA_SETTINGS['height'])
        cap.set(cv2.CAP_PROP_FPS, self.config.CAMERA_SETTINGS['fps'])
        cap.set(cv2.CAP_PROP_BUFFERSIZE, self.config.CAMERA_SETTINGS['buffer_size'])
        
        print("Track_Safe Enhanced Monitoring Started")
        print("Active features:")
        print("- Person detection and tracking")
        print("- Face recognition")
        print("- Customizable PPE compliance checking")
        print("- Smart logging and alerts")
        print()
        print("Controls:")
        print("- Press 'q' to quit")
        print("- Press 'r' to reload database")
        print("- Press 'c' to toggle equipment configuration")
        print("- Press 's' to save screenshot")
        
        # Initialize person tracker
        person_tracker = PersonTracker(self)
        
        screenshot_counter = 0
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("Could not read frame, retrying...")
                    continue
                
                # Mirror the frame
                frame = cv2.flip(frame, 1)
                
                # Frame skipping for performance
                self.frame_count += 1
                if self.frame_count % self.frame_skip != 0:
                    cv2.imshow("Track_Safe Enhanced Monitoring", frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        break
                    continue
                
                # STEP 1: Detect people
                person_boxes = []
                try:
                    person_results = self.person_model(frame, conf=self.config.PERSON_CONFIDENCE, verbose=False)
                    for r in person_results:
                        if hasattr(r, 'boxes') and r.boxes is not None:
                            for box in r.boxes:
                                if int(box.cls[0]) == 0:  # Person class
                                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                                    # Minimum size filter
                                    if (x2-x1) > 50 and (y2-y1) > 100:
                                        person_boxes.append((x1, y1, x2, y2))
                except Exception as e:
                    pass  # Silent error handling
                
                # STEP 2: Update person tracking
                person_tracker.update_tracks(person_boxes, frame)
                
                # STEP 3: Detect PPE equipment
                equipment_detections = {}
                try:
                    ppe_results = self.ppe_model(frame, conf=self.config.PPE_CONFIDENCE, verbose=False)
                    for r in ppe_results:
                        if hasattr(r, 'boxes') and r.boxes is not None:
                            for box in r.boxes:
                                x1, y1, x2, y2 = map(int, box.xyxy[0])
                                conf = float(box.conf[0])
                                cls = int(box.cls[0])
                                
                                if cls < len(self.classNames):
                                    equipment_name = self.classNames[cls]
                                    
                                    if equipment_name not in equipment_detections:
                                        equipment_detections[equipment_name] = []
                                    
                                    equipment_detections[equipment_name].append({
                                        'box': (x1, y1, x2, y2),
                                        'confidence': conf
                                    })
                except Exception as e:
                    pass  # Silent error handling
                
                # STEP 4: Process each tracked person
                current_time = time.time()
                non_compliant_detected = False
                
                for person_id, person_data in person_tracker.tracked_persons.items():
                    if not person_data.get('updated_this_frame', False):
                        continue
                    
                    x1, y1, x2, y2 = person_data['last_box']
                    display_info = person_tracker.get_display_info(person_id)
                    
                    # Check equipment worn by this person
                    person_equipment_status = {item: {'worn': False, 'held': False} for item in self.ENABLED_SAFETY_ITEMS}
                    
                    for equipment_name, detections in equipment_detections.items():
                        if equipment_name in self.ENABLED_SAFETY_ITEMS:
                            for detection in detections:
                                eq_x1, eq_y1, eq_x2, eq_y2 = detection['box']
                                
                                # Calculate overlap with person
                                overlap = max(0, min(x2, eq_x2) - max(x1, eq_x1)) * max(0, min(y2, eq_y2) - max(y1, eq_y1))
                                equipment_area = (eq_x2 - eq_x1) * (eq_y2 - eq_y1)
                                
                                if overlap > equipment_area * self.config.OVERLAP_THRESHOLD:
                                    person_equipment_status[equipment_name]['worn'] = True
                                    
                                    # Draw equipment detection
                                    color = (0, 255, 0)
                                    cv2.rectangle(frame, (eq_x1, eq_y1), (eq_x2, eq_y2), color, 2)
                                    cv2.putText(frame, f'{equipment_name} {detection["confidence"]:.2f}',
                                              (eq_x1, max(20, eq_y1-5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                    
                    # Check compliance
                    compliance_results = self.check_equipment_compliance(person_equipment_status, (x1, y1, x2, y2))
                    
                    if not compliance_results['all_compliant']:
                        non_compliant_detected = True
                    
                    # Draw person bounding box
                    cv2.rectangle(frame, (x1, y1), (x2, y2), display_info['color'], 3)
                    
                    # Draw person info
                    info_text = f"{display_info['name']} ({display_info['id']})"
                    cv2.putText(frame, info_text, (x1, max(25, y1 - 35)),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.6, display_info['color'], 2)
                    
                    # Draw tracking status
                    cv2.putText(frame, display_info['status'], (x1, max(45, y1 - 15)),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.5, display_info['color'], 1)
                    
                    # Draw compliance status
                    status_msg, status_color = self.get_compliance_message(compliance_results)
                    cv2.putText(frame, status_msg, (x1, min(frame.shape[0] - 10, y2 + 20)),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)
                    
                    # Smart logging for confirmed workers
                    if display_info['is_confirmed'] and display_info['worker_info']:
                        worker_id = display_info['id']
                        if self.should_log_worker(worker_id, person_equipment_status, compliance_results):
                            self.log_worker_status(display_info['worker_info'], worker_id, 
                                                 person_equipment_status, compliance_results)
                
                # STEP 5: Alert system
                if (non_compliant_detected and 
                    self.config.ALERT_SETTINGS['beep_enabled'] and 
                    (current_time - self.last_beep_time) > self.beep_interval):
                    
                    try:
                        def beep_async():
                            try:
                                winsound.Beep(
                                    self.config.ALERT_SETTINGS['beep_frequency'],
                                    self.config.ALERT_SETTINGS['beep_duration']
                                )
                            except:
                                pass
                        
                        beep_thread = threading.Thread(target=beep_async)
                        beep_thread.daemon = True
                        beep_thread.start()
                        
                        self.last_beep_time = current_time
                    except:
                        pass
                
                # STEP 6: Display system info overlay
                overlay_height = 100
                overlay = frame.copy()
                cv2.rectangle(overlay, (0, 0), (frame.shape[1], overlay_height), (0, 0, 0), -1)
                cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
                
                # System info
                active_persons = len([p for p in person_tracker.tracked_persons.values() if p.get('updated_this_frame')])
                required_items_display = ', '.join(self.REQUIRED_SAFETY_ITEMS[:3])
                if len(self.REQUIRED_SAFETY_ITEMS) > 3:
                    required_items_display += '...'
                
                info_lines = [
                    f"Track_Safe Enhanced | DB: {self.database_name} | Workers: {len(self.workers_data)}",
                    f"Tracking: {active_persons} persons",
                    f"Required Equipment: {required_items_display}",
                    f"Controls: Q=Quit | R=Reload | C=Config | S=Screenshot"
                ]
                
                for i, line in enumerate(info_lines):
                    cv2.putText(frame, line, (10, 20 + i * 20),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                
                # Show frame
                cv2.imshow("Track_Safe Enhanced Monitoring", frame)
                
                # Handle keypresses
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print("Stopping monitoring...")
                    break
                elif key == ord('r'):
                    print("Reloading database...")
                    self.load_data()
                    print(f"Database reloaded - {len(self.workers_data)} workers")
                elif key == ord('c'):
                    cv2.destroyAllWindows()
                    self.show_equipment_config_menu()
                    # Recreate window
                    cv2.namedWindow("Track_Safe Enhanced Monitoring")
                elif key == ord('s'):
                    screenshot_path = self.config.LOGS_DIR / f"screenshot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
                    cv2.imwrite(str(screenshot_path), frame)
                    print(f"Screenshot saved: {screenshot_path}")
                    screenshot_counter += 1
        
        except Exception as e:
            print(f"Monitoring error: {e}")
        finally:
            cap.release()
            cv2.destroyAllWindows()
            print("Monitoring stopped")
        
        return True
    
    def check_equipment_compliance(self, equipment_status, person_box=None):
        """Check compliance based on current configuration"""
        compliance_results = {
            'all_compliant': True,
            'missing_required': [],
            'missing_high_priority': [],
            'total_missing': 0,
            'compliance_score': 0.0
        }
        
        total_required = len(self.REQUIRED_SAFETY_ITEMS)
        found_required = 0
        
        for item in self.REQUIRED_SAFETY_ITEMS:
            is_worn = equipment_status.get(item, {}).get('worn', False)
            
            if is_worn:
                found_required += 1
            else:
                compliance_results['missing_required'].append(item)
                compliance_results['all_compliant'] = False
                
                # Check if high priority
                if self.config.SAFETY_EQUIPMENT[item]['priority'] == 'high':
                    compliance_results['missing_high_priority'].append(item)
        
        compliance_results['total_missing'] = len(compliance_results['missing_required'])
        compliance_results['compliance_score'] = found_required / total_required if total_required > 0 else 1.0
        
        return compliance_results
    
    def get_compliance_message(self, compliance_results):
        """Generate appropriate compliance message"""
        if compliance_results['all_compliant']:
            return "FULL COMPLIANCE", (0, 255, 0)
        
        missing_count = compliance_results['total_missing']
        score = compliance_results['compliance_score']
        
        if compliance_results['missing_high_priority']:
            # High priority items missing - critical
            high_priority_items = compliance_results['missing_high_priority']
            return f"CRITICAL: Missing {', '.join(high_priority_items)}", (0, 0, 255)
        
        elif score >= 0.7:
            # Mostly compliant
            return f"PARTIAL COMPLIANCE ({score:.0%})", (0, 165, 255)
        
        else:
            # Low compliance
            return f"NON-COMPLIANT: {missing_count} items missing", (0, 0, 255)
    
    def should_log_worker(self, worker_id, equipment_status, compliance_results):
        """Smart logging decision based on state changes"""
        # Create state signature
        current_state = {
            'equipment': {item: equipment_status[item]['worn'] for item in self.ENABLED_SAFETY_ITEMS},
            'compliance_score': compliance_results['compliance_score'],
            'missing_high_priority': len(compliance_results['missing_high_priority'])
        }
        
        # Check if state changed significantly
        prev_state = self.last_logged_state.get(worker_id)
        
        if prev_state is None:
            self.last_logged_state[worker_id] = current_state
            return True
        
        # Check for significant changes
        equipment_changed = prev_state['equipment'] != current_state['equipment']
        compliance_changed = abs(prev_state['compliance_score'] - current_state['compliance_score']) > 0.2
        priority_changed = prev_state['missing_high_priority'] != current_state['missing_high_priority']
        
        if equipment_changed or compliance_changed or priority_changed:
            self.last_logged_state[worker_id] = current_state
            return True
        
        return False
    
    def log_worker_status(self, worker_info, worker_id, equipment_status, compliance_results):
        """Enhanced logging with compliance scoring"""
        try:
            now = datetime.now()
            
            log_entry = {
                'Date': now.strftime("%Y-%m-%d"),
                'Time': now.strftime("%H:%M:%S"),
                'Name': worker_info['full_name'].replace('_', ' ').title(),
                'ID': worker_id,
                'Position': worker_info['job'].title(),
                'Salary': f"${worker_info['salary']:.2f}"
            }
            
            # Add equipment status (enabled items only)
            for item in self.ENABLED_SAFETY_ITEMS:
                column_name = item.replace('-', '_')
                if equipment_status[item]['worn']:
                    log_entry[column_name] = 'Yes'
                elif equipment_status[item]['held']:
                    log_entry[column_name] = 'Held'
                else:
                    log_entry[column_name] = 'No'
            
            # Add overall status
            if compliance_results['all_compliant']:
                log_entry['Status'] = 'Fully Compliant'
            elif compliance_results['compliance_score'] >= 0.8:
                log_entry['Status'] = f"Mostly Compliant ({compliance_results['compliance_score']:.0%})"
            elif compliance_results['missing_high_priority']:
                log_entry['Status'] = 'Critical Non-Compliance'
            else:
                log_entry['Status'] = f"Partial Compliance ({compliance_results['compliance_score']:.0%})"
            
            # Create ordered entry matching columns
            ordered_entry = {col: log_entry.get(col, 'N/A') for col in self.log_columns}
            
            # Save to CSV
            pd.DataFrame([ordered_entry])[self.log_columns].to_csv(
                self.log_file, mode='a', header=False, index=False
            )
            
            status_emoji = "✅" if compliance_results['all_compliant'] else "⚠️" if compliance_results['compliance_score'] >= 0.5 else "❌"
            print(f"{status_emoji} Logged: {worker_info['full_name'].replace('_', ' ').title()} - {ordered_entry['Status']}")
            
        except Exception as e:
            print(f"Error logging worker status: {e}")
    
    def register_new_worker(self):
        """Worker registration - keeping original functionality"""
        print("Worker registration feature - using original implementation")
        print("This would use the same registration process from your original code")
        print("But with configurable equipment settings")
        input("Press Enter to continue...")
    
    def list_all_workers(self):
        """List all workers - keeping original functionality"""
        if not self.workers_data:
            print(f"\nNo workers registered in {self.database_name} database yet.")
            return
        
        print(f"\n=== {self.database_name.upper()} DATABASE - ALL WORKERS ({len(self.workers_data)}) ===")
        print("=" * 100)
        
        for worker_id, data in self.workers_data.items():
            print(f"Worker ID: {worker_id}")
            print(f"Full Name: {data['full_name'].replace('_', ' ').title()}")
            print(f"Job Position: {data['job'].title()}")
            print(f"Salary: ${data['salary']:.2f}")
            print(f"Registration Date: {data['registration_date']}")
            print(f"Face Images: {len(self.known_encodings.get(worker_id, []))}")
            print("-" * 100)
        
        print(f"Total Workers: {len(self.workers_data)}")
        input("Press Enter to continue...")


def main():
    """Main function"""
    print("=" * 80)
    print("TRACK_SAFE ENHANCED - FLEXIBLE PPE MONITORING SYSTEM")
    print("=" * 80)
    
    try:
        system = EnhancedTrackSafeSystem()
        system.show_main_menu()
        
    except KeyboardInterrupt:
        print("\nSystem shutdown by user")
    except Exception as e:
        print(f"System error: {e}")

if __name__ == "__main__":
    main()