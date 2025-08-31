"""
Track_Safe Complete System with Excel Integration
Professional PPE Monitoring and Worker Recognition System
Version: 2.0 Final - Complete Code
"""

import cv2
import face_recognition
import numpy as np
import os
import csv
import pickle
import sqlite3
import time
from datetime import datetime, timedelta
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

# Excel integration imports
try:
    import openpyxl
    from openpyxl.styles import Font, PatternFill, Border, Side, Alignment
    from openpyxl.chart import BarChart, Reference
    EXCEL_AVAILABLE = True
    print("✅ Excel integration available")
except ImportError:
    EXCEL_AVAILABLE = False
    print("⚠️ Excel integration not available. Install: pip install pandas openpyxl")

# Import configuration
from config import config

class ExcelIntegration:
    """Excel integration for Track_Safe system"""
    
    def __init__(self, system):
        self.system = system
        self.excel_folder = Path("excel_reports")
        self.excel_folder.mkdir(exist_ok=True)
        
        # Excel file paths
        self.daily_report_file = self.excel_folder / f"Daily_Report_{datetime.now().strftime('%Y%m%d')}.xlsx"
        self.workers_excel_file = self.excel_folder / "Workers_Database.xlsx"
        self.compliance_report_file = self.excel_folder / "Compliance_Analytics.xlsx"
    
    def export_daily_report(self):
        """Export daily compliance report to Excel"""
        if not EXCEL_AVAILABLE:
            print("Excel integration not available. Please install: pip install pandas openpyxl")
            return None
            
        try:
            print("Generating daily Excel report...")
            
            # Read CSV log file
            if not self.system.log_file.exists():
                print("No log data found for today")
                return None
            
            df = pd.read_csv(self.system.log_file)
            
            # Filter today's data
            today = datetime.now().strftime("%Y-%m-%d")
            today_data = df[df['Date'] == today].copy()
            
            if today_data.empty:
                print("No data for today")
                return None
            
            # Create Excel workbook
            with pd.ExcelWriter(self.daily_report_file, engine='openpyxl') as writer:
                
                # 1. Raw Data Sheet
                today_data.to_excel(writer, sheet_name='Raw_Data', index=False)
                
                # 2. Summary Sheet
                summary_data = self.generate_summary_data(today_data)
                summary_data.to_excel(writer, sheet_name='Summary', index=False)
                
                # 3. Compliance by Worker
                worker_compliance = self.generate_worker_compliance(today_data)
                worker_compliance.to_excel(writer, sheet_name='Worker_Compliance', index=False)
                
                # 4. Equipment Analysis
                equipment_analysis = self.generate_equipment_analysis(today_data)
                equipment_analysis.to_excel(writer, sheet_name='Equipment_Analysis', index=False)
                
                # 5. Hourly Breakdown
                hourly_data = self.generate_hourly_breakdown(today_data)
                hourly_data.to_excel(writer, sheet_name='Hourly_Breakdown', index=False)
            
            # Format the Excel file
            self.format_excel_report(self.daily_report_file)
            
            print(f"✅ Daily report exported to: {self.daily_report_file}")
            return self.daily_report_file
            
        except Exception as e:
            print(f"❌ Error exporting daily report: {e}")
            return None
    
    def generate_summary_data(self, data):
        """Generate summary statistics"""
        total_detections = len(data)
        unique_workers = data['Name'].nunique() if not data.empty else 0
        
        # Compliance stats
        fully_compliant = len(data[data['Status'] == 'Fully Compliant'])
        critical_violations = len(data[data['Status'] == 'Critical Non-Compliance'])
        partial_compliance = len(data[data['Status'].str.contains('Partial', na=False)])
        
        # Equipment stats
        equipment_cols = [col for col in data.columns if col in [item.replace('-', '_') for item in self.system.ENABLED_SAFETY_ITEMS]]
        equipment_stats = {}
        
        for col in equipment_cols:
            if col in data.columns:
                yes_count = len(data[data[col] == 'Yes'])
                no_count = len(data[data[col] == 'No'])
                equipment_stats[col] = {
                    'Compliance_Rate': f"{(yes_count / total_detections * 100):.1f}%" if total_detections > 0 else "0%",
                    'Yes_Count': yes_count,
                    'No_Count': no_count
                }
        
        # Create summary DataFrame
        summary_rows = [
            ['Metric', 'Value'],
            ['Total Detections', total_detections],
            ['Unique Workers', unique_workers],
            ['Fully Compliant', f"{fully_compliant} ({(fully_compliant/total_detections*100):.1f}%)" if total_detections > 0 else "0"],
            ['Critical Violations', f"{critical_violations} ({(critical_violations/total_detections*100):.1f}%)" if total_detections > 0 else "0"],
            ['Partial Compliance', f"{partial_compliance} ({(partial_compliance/total_detections*100):.1f}%)" if total_detections > 0 else "0"],
            ['', ''],
            ['Equipment Compliance Rates', '']
        ]
        
        for equipment, stats in equipment_stats.items():
            summary_rows.append([equipment.replace('_', ' '), stats['Compliance_Rate']])
        
        return pd.DataFrame(summary_rows)
    
    def generate_worker_compliance(self, data):
        """Generate worker-specific compliance data"""
        worker_stats = []
        
        for worker in data['Name'].unique():
            worker_data = data[data['Name'] == worker]
            
            total_detections = len(worker_data)
            fully_compliant = len(worker_data[worker_data['Status'] == 'Fully Compliant'])
            critical_violations = len(worker_data[worker_data['Status'] == 'Critical Non-Compliance'])
            
            compliance_rate = (fully_compliant / total_detections * 100) if total_detections > 0 else 0
            
            # Get worker info
            worker_id = worker_data['ID'].iloc[0] if not worker_data['ID'].empty else 'Unknown'
            position = worker_data['Position'].iloc[0] if not worker_data['Position'].empty else 'Unknown'
            
            worker_stats.append({
                'Worker_Name': worker,
                'Worker_ID': worker_id,
                'Position': position,
                'Total_Detections': total_detections,
                'Fully_Compliant': fully_compliant,
                'Critical_Violations': critical_violations,
                'Compliance_Rate': f"{compliance_rate:.1f}%",
                'Status': 'Excellent' if compliance_rate >= 90 else 'Good' if compliance_rate >= 70 else 'Needs Improvement'
            })
        
        return pd.DataFrame(worker_stats)
    
    def generate_equipment_analysis(self, data):
        """Generate equipment-specific analysis"""
        equipment_analysis = []
        
        equipment_cols = [col for col in data.columns if col in [item.replace('-', '_') for item in self.system.ENABLED_SAFETY_ITEMS]]
        
        for col in equipment_cols:
            if col in data.columns:
                total = len(data)
                yes_count = len(data[data[col] == 'Yes'])
                no_count = len(data[data[col] == 'No'])
                held_count = len(data[data[col] == 'Held'])
                
                compliance_rate = (yes_count / total * 100) if total > 0 else 0
                
                # Get priority from config
                equipment_name = col.replace('_', '-')
                priority = 'Unknown'
                if equipment_name in self.system.config.SAFETY_EQUIPMENT:
                    priority = self.system.config.SAFETY_EQUIPMENT[equipment_name]['priority'].title()
                
                equipment_analysis.append({
                    'Equipment': col.replace('_', ' '),
                    'Priority': priority,
                    'Total_Checks': total,
                    'Wearing_Count': yes_count,
                    'Not_Wearing_Count': no_count,
                    'Holding_Count': held_count,
                    'Compliance_Rate': f"{compliance_rate:.1f}%",
                    'Status': 'Excellent' if compliance_rate >= 95 else 'Good' if compliance_rate >= 85 else 'Needs Attention'
                })
        
        return pd.DataFrame(equipment_analysis)
    
    def generate_hourly_breakdown(self, data):
        """Generate hourly compliance breakdown"""
        # Add hour column
        data['Hour'] = pd.to_datetime(data['Time']).dt.hour
        
        hourly_stats = []
        
        for hour in range(24):
            hour_data = data[data['Hour'] == hour]
            
            if not hour_data.empty:
                total = len(hour_data)
                compliant = len(hour_data[hour_data['Status'] == 'Fully Compliant'])
                compliance_rate = (compliant / total * 100) if total > 0 else 0
                
                hourly_stats.append({
                    'Hour': f"{hour:02d}:00",
                    'Total_Detections': total,
                    'Compliant': compliant,
                    'Non_Compliant': total - compliant,
                    'Compliance_Rate': f"{compliance_rate:.1f}%"
                })
        
        return pd.DataFrame(hourly_stats)
    
    def format_excel_report(self, file_path):
        """Format Excel report with styling"""
        if not EXCEL_AVAILABLE:
            return
            
        try:
            wb = openpyxl.load_workbook(file_path)
            
            # Define styles
            header_font = Font(bold=True, color="FFFFFF")
            header_fill = PatternFill(start_color="366092", end_color="366092", fill_type="solid")
            border = Border(left=Side(style='thin'), right=Side(style='thin'), 
                          top=Side(style='thin'), bottom=Side(style='thin'))
            center_alignment = Alignment(horizontal="center", vertical="center")
            
            for sheet_name in wb.sheetnames:
                ws = wb[sheet_name]
                
                # Auto-adjust column widths
                for column in ws.columns:
                    max_length = 0
                    column_letter = column[0].column_letter
                    
                    for cell in column:
                        try:
                            if len(str(cell.value)) > max_length:
                                max_length = len(str(cell.value))
                        except:
                            pass
                    
                    adjusted_width = min(max_length + 2, 50)
                    ws.column_dimensions[column_letter].width = adjusted_width
                
                # Format header row
                if ws.max_row > 0:
                    for cell in ws[1]:
                        cell.font = header_font
                        cell.fill = header_fill
                        cell.alignment = center_alignment
                        cell.border = border
                
                # Format data cells
                for row in ws.iter_rows(min_row=2):
                    for cell in row:
                        cell.border = border
                        cell.alignment = center_alignment
            
            wb.save(file_path)
            
        except Exception as e:
            print(f"Error formatting Excel file: {e}")
    
    def export_workers_database(self):
        """Export workers database to Excel"""
        if not EXCEL_AVAILABLE:
            print("Excel integration not available. Please install: pip install pandas openpyxl")
            return None
            
        try:
            workers_data = []
            
            for worker_id, data in self.system.workers_data.items():
                workers_data.append({
                    'Worker_ID': worker_id,
                    'First_Name': data['first_name'],
                    'Middle_Name': data['middle_name'],
                    'Last_Name': data['last_name'],
                    'Full_Name': data['full_name'].replace('_', ' ').title(),
                    'Job_Position': data['job'].title(),
                    'Salary': data['salary'],
                    'Registration_Date': data['registration_date'],
                    'Face_Images_Count': len(self.system.known_encodings.get(worker_id, []))
                })
            
            df = pd.DataFrame(workers_data)
            
            with pd.ExcelWriter(self.workers_excel_file, engine='openpyxl') as writer:
                df.to_excel(writer, sheet_name='Workers_Database', index=False)
            
            self.format_excel_report(self.workers_excel_file)
            
            print(f"✅ Workers database exported to: {self.workers_excel_file}")
            return self.workers_excel_file
            
        except Exception as e:
            print(f"❌ Error exporting workers database: {e}")
            return None
    
    def import_workers_from_excel(self, excel_file_path):
        """Import workers from Excel file"""
        if not EXCEL_AVAILABLE:
            print("Excel integration not available. Please install: pip install pandas openpyxl")
            return False
            
        try:
            if not os.path.exists(excel_file_path):
                print(f"Excel file not found: {excel_file_path}")
                return False
            
            df = pd.read_excel(excel_file_path)
            
            required_columns = ['First_Name', 'Last_Name', 'Job_Position', 'Salary']
            if not all(col in df.columns for col in required_columns):
                print(f"Excel file must contain columns: {required_columns}")
                return False
            
            imported_count = 0
            
            for _, row in df.iterrows():
                # Generate worker data
                first_name = str(row['First_Name']).strip()
                middle_name = str(row.get('Middle_Name', '')).strip() if pd.notna(row.get('Middle_Name')) else ''
                last_name = str(row['Last_Name']).strip()
                job = str(row['Job_Position']).strip().lower()
                salary = float(row['Salary'])
                
                # Create full name
                if middle_name:
                    full_name = f"{first_name}_{middle_name}_{last_name}"
                else:
                    full_name = f"{first_name}_{last_name}"
                
                # Check if worker already exists
                worker_exists = any(
                    data['full_name'].lower() == full_name.lower() 
                    for data in self.system.workers_data.values()
                )
                
                if worker_exists:
                    print(f"Worker already exists: {full_name}")
                    continue
                
                # Generate new worker ID
                worker_id = self.system.generate_worker_id()
                
                # Prepare worker data
                worker_info = {
                    'first_name': first_name,
                    'middle_name': middle_name,
                    'last_name': last_name,
                    'full_name': full_name,
                    'salary': salary,
                    'job': job,
                    'folder': f"{self.system.database_name}_{full_name}_{worker_id}",
                    'registration_date': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                }
                
                # Save to database (without face encodings for now)
                if self.system.save_worker_to_database(worker_id, worker_info, []):
                    self.system.workers_data[worker_id] = worker_info
                    imported_count += 1
                    print(f"Imported worker: {full_name} (ID: {worker_id})")
            
            print(f"✅ Successfully imported {imported_count} workers from Excel")
            return True
            
        except Exception as e:
            print(f"❌ Error importing workers from Excel: {e}")
            return False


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
                        
                        print(f"✅ Recognized: {worker_info['full_name'].replace('_', ' ').title()}")
        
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
        self.database_loaded = False
        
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
        
        # Initialize Excel integration
        if EXCEL_AVAILABLE:
            self.excel = ExcelIntegration(self)
            print("✅ Excel integration initialized")
        else:
            self.excel = None
            print("⚠️ Excel integration disabled - missing dependencies")
    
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
        
        print(f"✅ Equipment configuration loaded:")
        print(f"  Required items: {len(self.REQUIRED_SAFETY_ITEMS)}")
        print(f"  Enabled items: {len(self.ENABLED_SAFETY_ITEMS)}")
        
        for item in self.REQUIRED_SAFETY_ITEMS:
            if item in self.config.SAFETY_EQUIPMENT:
                priority = self.config.SAFETY_EQUIPMENT[item]['priority']
                print(f"    - {item} - Priority: {priority}")
    
    def setup_logging(self):
        """Setup logging system"""
        self.log_file = self.config.LOG_SETTINGS['log_file']
        self.last_logged_state = {}
        self.last_beep_time = 0
        self.beep_interval = self.config.ALERT_SETTINGS['beep_interval']
        
        # Initialize log file if not exists
        if not self.log_file.exists():
            pd.DataFrame(columns=self.log_columns).to_csv(self.log_file, index=False)
            print(f"✅ Initialized log file: {self.log_file}")
    
    def show_welcome_screen(self):
        """Welcome screen with instructions"""
        print("\n" + "="*80)
        print("TRACK_SAFE - ENHANCED SAFETY MONITORING SYSTEM WITH EXCEL")
        print("="*80)
        print()
        print("🎯 Welcome to Track_Safe Professional!")
        print()
        print("📋 Features:")
        print("   ✅ Real-time PPE compliance monitoring")
        print("   ✅ Worker face recognition and tracking") 
        print("   ✅ Customizable equipment configuration")
        print("   ✅ Excel reports and analytics")
        print("   ✅ Smart logging and alerts")
        print()
        print("🚀 Getting Started:")
        print("   1. Load/Create database (Option 6)")
        print("   2. Configure equipment settings (Option 4)")
        print("   3. Start monitoring (Option 1)")
        print("   4. Generate Excel reports (Option 8)")
        print()
        input("Press Enter to continue...")
    
    def check_database_status(self):
        """Check database loading status"""
        if not self.database_loaded:
            print("\n⚠️ Warning: No database loaded!")
            print("Please load a database first using option 6")
            print()
            choice = input("Would you like to load a database now? (y/n): ").lower().strip()
            if choice == 'y':
                self.setup_database()
                return self.database_loaded
            return False
        return True
    
    def generate_worker_id(self):
        """Generate unique 3-digit worker ID"""
        if not self.workers_data:
            return "001"
        
        existing_ids = [int(worker_id) for worker_id in self.workers_data.keys()]
        max_id = max(existing_ids)
        new_id = max_id + 1
        return f"{new_id:03d}"
    
    def save_worker_to_database(self, worker_id, worker_data, encodings):
        """Save worker data to SQLite database"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Serialize encodings
            encodings_blob = pickle.dumps(encodings)
            
            cursor.execute('''
                INSERT OR REPLACE INTO workers 
                (id, first_name, middle_name, last_name, full_name, salary, job, folder_name, registration_date, face_encodings)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                worker_id,
                worker_data['first_name'],
                worker_data['middle_name'],
                worker_data['last_name'],
                worker_data['full_name'],
                worker_data['salary'],
                worker_data['job'],
                worker_data['folder'],
                worker_data['registration_date'],
                encodings_blob
            ))
            
            conn.commit()
            conn.close()
            return True
            
        except Exception as e:
            print(f"❌ Error saving worker to database: {e}")
            return False
    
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
            print(f"✅ Created database folder: {self.database_folder}")
        
        # Setup SQLite database
        self.db_path = os.path.join(self.database_folder, f"{database_name}.db")
        
        if self.initialize_sqlite_database():
            # Load existing data
            self.load_data()
            
            # Update logging setup with new path
            self.setup_logging()
            
            self.database_loaded = True
            print(f"✅ Database loaded successfully!")
            print(f"📁 Path: {os.path.abspath(self.db_path)}")
            print(f"👥 Registered workers: {len(self.workers_data)}")
        else:
            print("❌ Failed to initialize database")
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
            print("✅ Database initialized successfully")
            return True
            
        except Exception as e:
            print(f"❌ Error initializing database: {e}")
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
            print(f"✅ Loaded {len(self.workers_data)} workers from database")
            
        except Exception as e:
            print(f"❌ Error loading data: {e}")
    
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
    
    def show_excel_menu(self):
        """Show Excel operations menu"""
        if not EXCEL_AVAILABLE:
            print("\n❌ Excel integration not available!")
            print("Please install required packages:")
            print("pip install pandas openpyxl")
            input("Press Enter to return...")
            return
            
        while True:
            print("\n" + "="*60)
            print("📊 EXCEL REPORTS & ANALYTICS")
            print("="*60)
            print("1. 📈 Export Daily Report to Excel")
            print("2. 👥 Export Workers Database to Excel")
            print("3. 📥 Import Workers from Excel")
            print("4. 📊 Generate 7-Day Compliance Analytics")
            print("5. 📊 Generate 30-Day Compliance Analytics")
            print("6. 📁 Open Excel Reports Folder")
            print("7. 🔙 Return to Main Menu")
            
            if EXCEL_AVAILABLE:
                print(f"\n📂 Reports saved to: {self.excel.excel_folder}")
            
            try:
                choice = int(input("\nSelect option (1-7): ").strip())
                
                if choice == 1:
                    print("📈 Generating daily report...")
                    file_path = self.excel.export_daily_report()
                    if file_path:
                        print(f"✅ Daily report exported successfully!")
                        choice2 = input("Open the file now? (y/n): ").lower()
                        if choice2 == 'y':
                            try:
                                os.startfile(str(file_path))
                            except:
                                print(f"Please open manually: {file_path}")
                
                elif choice == 2:
                    print("👥 Exporting workers database...")
                    file_path = self.excel.export_workers_database()
                    if file_path:
                        print(f"✅ Workers database exported successfully!")
                        choice2 = input("Open the file now? (y/n): ").lower()
                        if choice2 == 'y':
                            try:
                                os.startfile(str(file_path))
                            except:
                                print(f"Please open manually: {file_path}")
                
                elif choice == 3:
                    print("📥 Import workers from Excel")
                    print("Required columns: First_Name, Last_Name, Job_Position, Salary")
                    print("Optional columns: Middle_Name")
                    excel_file = input("Enter Excel file path (or drag and drop): ").strip().strip('"')
                    if self.excel.import_workers_from_excel(excel_file):
                        print("✅ Workers imported successfully!")
                        self.load_data()  # Refresh data
                    else:
                        print("❌ Import failed")
                
                elif choice == 4:
                    print("📊 Generating 7-day compliance analytics...")
                    print("Feature coming soon!")
                
                elif choice == 5:
                    print("📊 Generating 30-day compliance analytics...")
                    print("Feature coming soon!")
                
                elif choice == 6:
                    excel_folder = Path("excel_reports")
                    if excel_folder.exists():
                        try:
                            os.startfile(str(excel_folder))
                        except:
                            print(f"Please open manually: {excel_folder}")
                    else:
                        print("Excel reports folder not found")
                
                elif choice == 7:
                    break
                
                else:
                    print("❌ Invalid choice")
                    
            except ValueError:
                print("❌ Please enter a valid number")
    
    def show_main_menu(self):
        """Enhanced main menu with Excel integration"""
        # Show welcome screen first time
        self.show_welcome_screen()
        
        while True:
            print("\n" + "="*80)
            print("🛡️ TRACK_SAFE - ENHANCED WORKER RECOGNITION & PPE MONITORING")
            print("="*80)
            
            # Show system status
            if self.database_loaded:
                print(f"📊 Database: {self.database_name} | Workers: {len(self.workers_data)}")
                db_status = "✅ Loaded"
            else:
                print("📊 Database: Not loaded")
                db_status = "❌ Not loaded"
            
            print(f"🦺 Equipment: {len(self.REQUIRED_SAFETY_ITEMS)} required, {len(self.ENABLED_SAFETY_ITEMS)} enabled")
            
            if EXCEL_AVAILABLE:
                print("📈 Excel Integration: ✅ Available")
            else:
                print("📈 Excel Integration: ❌ Disabled")
            print()
            
            print("🎯 MONITORING:")
            print("1. 🚀 Start Track_Safe Monitoring")
            print("2. 👤 Register New Worker")
            print("3. 👥 List All Workers")
            print()
            
            print("⚙️ CONFIGURATION:")
            print("4. 🦺 Equipment Configuration")
            print("5. ℹ️ System Information")
            print("6. 💾 Load/Create Database")
            print()
            
            print("📊 REPORTS & ANALYTICS:")
            print("8. 📈 Excel Reports & Analytics")
            print()
            
            print("🚪 EXIT:")
            print("7. ❌ Exit System")
            
            print(f"\nStatus: {db_status}")
            
            try:
                choice = int(input("\nSelect option (1-8): ").strip())
                
                if choice == 1:
                    if self.check_database_status():
                        print("🚀 Starting Track_Safe monitoring...")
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
                    print("🔚 Track_Safe system shutdown!")
                    break
                
                elif choice == 8:
                    self.show_excel_menu()
                
                else:
                    print("❌ Invalid choice. Please select 1-8.")
                    
            except ValueError:
                print("❌ Please enter a valid number.")
    
    def show_equipment_config_menu(self):
        """Equipment configuration menu"""
        while True:
            print("\n" + "="*60)
            print("🦺 SAFETY EQUIPMENT CONFIGURATION")
            print("="*60)
            print("Current equipment settings:")
            print()
            
            for i, (name, config_data) in enumerate(self.config.SAFETY_EQUIPMENT.items(), 1):
                status = "✅ ENABLED" if config_data['enabled'] else "❌ DISABLED"
                required = "🔴 REQUIRED" if config_data['required'] else "🟡 OPTIONAL"
                priority = config_data['priority'].upper()
                
                print(f"{i}. {name}")
                print(f"   Status: {status} | {required} | Priority: {priority}")
            
            print(f"\n{len(self.config.SAFETY_EQUIPMENT) + 1}. 💾 Save current configuration")
            print(f"{len(self.config.SAFETY_EQUIPMENT) + 2}. 📥 Load saved configuration")
            print(f"{len(self.config.SAFETY_EQUIPMENT) + 3}. 🔄 Reset to defaults")
            print(f"{len(self.config.SAFETY_EQUIPMENT) + 4}. 🔙 Return to main menu")
            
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
                        print(f"✅ Configuration saved to: {saved_path}")
                
                elif choice == len(self.config.SAFETY_EQUIPMENT) + 2:
                    # Load configuration
                    filename = input("Enter filename (default: custom_config.json): ").strip()
                    if not filename:
                        filename = "custom_config.json"
                    
                    if self.config.load_custom_config(filename):
                        print("✅ Configuration loaded successfully")
                        self.update_equipment_lists()
                    else:
                        print("❌ Could not load configuration file")
                
                elif choice == len(self.config.SAFETY_EQUIPMENT) + 3:
                    # Reset to defaults
                    confirm = input("Reset all settings to defaults? (y/n): ").lower()
                    if confirm == 'y':
                        from config import TrackSafeConfig
                        self.config = TrackSafeConfig()  # Reload default config
                        self.update_equipment_lists()
                        print("✅ Configuration reset to defaults")
                
                elif choice == len(self.config.SAFETY_EQUIPMENT) + 4:
                    # Return to main menu
                    break
                
                else:
                    print("❌ Invalid choice")
                    
            except ValueError:
                print("❌ Please enter a valid number")
    
    def configure_equipment(self, equipment_name):
        """Configure individual equipment settings"""
        config_data = self.config.SAFETY_EQUIPMENT[equipment_name]
        
        while True:
            print(f"\n--- Configuring {equipment_name} ---")
            print(f"1. Toggle enabled/disabled (Currently: {'✅ Enabled' if config_data['enabled'] else '❌ Disabled'})")
            print(f"2. Toggle required/optional (Currently: {'🔴 Required' if config_data['required'] else '🟡 Optional'})")
            print(f"3. Change priority (Currently: {config_data['priority']})")
            print("4. 🔙 Return to equipment menu")
            
            try:
                choice = int(input("Select option (1-4): ").strip())
                
                if choice == 1:
                    config_data['enabled'] = not config_data['enabled']
                    status = "enabled" if config_data['enabled'] else "disabled"
                    print(f"✅ {equipment_name} is now {status}")
                    self.update_equipment_lists()
                
                elif choice == 2:
                    if config_data['enabled']:
                        config_data['required'] = not config_data['required']
                        status = "required" if config_data['required'] else "optional"
                        print(f"✅ {equipment_name} is now {status}")
                        self.update_equipment_lists()
                    else:
                        print("❌ Cannot change required status for disabled equipment")
                
                elif choice == 3:
                    print("Select priority:")
                    print("1. 🔴 High")
                    print("2. 🟡 Medium") 
                    print("3. 🟢 Low")
                    
                    priority_choice = int(input("Select priority (1-3): ").strip())
                    if priority_choice == 1:
                        config_data['priority'] = 'high'
                    elif priority_choice == 2:
                        config_data['priority'] = 'medium'
                    elif priority_choice == 3:
                        config_data['priority'] = 'low'
                    else:
                        print("❌ Invalid priority choice")
                        continue
                    
                    print(f"✅ {equipment_name} priority set to {config_data['priority']}")
                
                elif choice == 4:
                    break
                
                else:
                    print("❌ Invalid choice")
                    
            except ValueError:
                print("❌ Please enter a valid number")
    
    def show_system_info(self):
        """Show comprehensive system information"""
        print("\n" + "="*70)
        print("ℹ️ TRACK_SAFE SYSTEM INFORMATION")
        print("="*70)
        
        # Model information
        model_info = self.config.get_model_info()
        print("\n🤖 MODEL INFORMATION:")
        print(f"PPE Model: {model_info['ppe_model']['path']}")
        print(f"  Status: {'✅ Found' if model_info['ppe_model']['exists'] else '❌ Not found'}")
        if model_info['ppe_model']['exists']:
            print(f"  Size: {model_info['ppe_model']['size_mb']:.1f} MB")
        
        print(f"Person Model: {model_info['person_model']['path']}")
        print(f"  Status: {'✅ Found' if model_info['person_model']['exists'] else '❌ Not found'}")
        
        # Equipment configuration
        print(f"\n🦺 EQUIPMENT CONFIGURATION:")
        print(f"Required items: {len(self.REQUIRED_SAFETY_ITEMS)}")
        print(f"Enabled items: {len(self.ENABLED_SAFETY_ITEMS)}")
        
        for priority in ['high', 'medium', 'low']:
            items = self.config.get_equipment_by_priority(priority)
            if items:
                priority_emoji = {'high': '🔴', 'medium': '🟡', 'low': '🟢'}[priority]
                print(f"  {priority_emoji} {priority.title()} priority: {', '.join(items)}")
        
        # Database information
        print(f"\n💾 DATABASE INFORMATION:")
        if self.database_loaded and self.database_name:
            print(f"Database: {self.database_name}")
            print(f"Registered workers: {len(self.workers_data)}")
            print(f"Database path: {self.db_path}")
        else:
            print("No database loaded")
        
        # System settings
        print(f"\n⚙️ SYSTEM SETTINGS:")
        print(f"Face recognition threshold: {self.config.FACE_RECOGNITION_THRESHOLD}")
        print(f"PPE detection confidence: {self.config.PPE_CONFIDENCE}")
        print(f"Person detection confidence: {self.config.PERSON_CONFIDENCE}")
        print(f"Alert beep interval: {self.config.ALERT_SETTINGS['beep_interval']}s")
        
        # Excel integration status
        print(f"\n📈 EXCEL INTEGRATION:")
        if EXCEL_AVAILABLE:
            print("Status: ✅ Available")
            print(f"Reports folder: {Path('excel_reports').absolute()}")
        else:
            print("Status: ❌ Disabled")
            print("Install with: pip install pandas openpyxl")
        
        input("\nPress Enter to continue...")
    
    def initialize_ppe_models(self):
        """Initialize PPE detection models with error handling"""
        try:
            print("🔄 Loading AI models...")
            
            # Check if models exist
            model_info = self.config.get_model_info()
            
            if not model_info['ppe_model']['exists']:
                print(f"❌ PPE model not found at: {model_info['ppe_model']['path']}")
                print("Available model files in project:")
                for file_path in Path('.').glob('*.pt'):
                    print(f"  - {file_path}")
                return False
            
            # Load PPE model
            print(f"Loading PPE model: {model_info['ppe_model']['path']}")
            self.ppe_model = YOLO(str(self.config.PPE_MODEL_PATH))
            print(f"✅ PPE model loaded ({model_info['ppe_model']['size_mb']:.1f} MB)")
            
            # Load person detection model
            if not model_info['person_model']['exists']:
                print("📥 Downloading YOLOv8 person detection model...")
            
            self.person_model = YOLO(str(self.config.PERSON_MODEL_PATH))
            print(f"✅ Person detection model loaded")
            
            return True
            
        except Exception as e:
            print(f"❌ Error loading models: {e}")
            print("Make sure you have:")
            print("1. Your PPE detection model (.pt file)")
            print("2. Internet connection for YOLOv8 download")
            return False
    
    def run_monitoring_system(self):
        """Run the enhanced monitoring system with Excel logging"""
        print("\n🔄 Initializing Track_Safe monitoring system...")
        
        # Initialize models
        if not self.initialize_ppe_models():
            print("❌ Cannot start monitoring - models not loaded")
            input("Press Enter to return to main menu...")
            return False
        
        print("✅ AI models loaded successfully")
        
        # Initialize camera
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("❌ Error: Could not open camera")
            input("Press Enter to return to main menu...")
            return False
        
        print("✅ Camera initialized successfully")
        
        # Apply camera settings
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.CAMERA_SETTINGS['width'])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.CAMERA_SETTINGS['height'])
        cap.set(cv2.CAP_PROP_FPS, self.config.CAMERA_SETTINGS['fps'])
        cap.set(cv2.CAP_PROP_BUFFERSIZE, self.config.CAMERA_SETTINGS['buffer_size'])
        
        print("🚀 Track_Safe Enhanced Monitoring Started")
        print("Active features:")
        print("- 👥 Person detection and tracking")
        print("- 🎯 Face recognition")
        print("- 🦺 Customizable PPE compliance checking")
        print("- 📊 Smart logging and Excel export")
        print("- 🔔 Real-time alerts")
        print()
        print("Controls:")
        print("- Press 'q' to quit")
        print("- Press 'r' to reload database")
        print("- Press 'c' to configure equipment")
        print("- Press 's' to save screenshot")
        print("- Press 'e' to export Excel report")
        
        # Initialize person tracker
        person_tracker = PersonTracker(self)
        
        screenshot_counter = 0
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("⚠️ Could not read frame, retrying...")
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
                    pass
                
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
                overlay_height = 120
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
                    f"Tracking: {active_persons} persons | Excel: {'Available' if EXCEL_AVAILABLE else 'Disabled'}",
                    f"Required Equipment: {required_items_display}",
                    f"Controls: Q=Quit | R=Reload | C=Config | S=Screenshot | E=Excel Export"
                ]
                
                for i, line in enumerate(info_lines):
                    cv2.putText(frame, line, (10, 20 + i * 20),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                
                # Show frame
                cv2.imshow("Track_Safe Enhanced Monitoring", frame)
                
                # Handle keypresses
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print("🛑 Stopping monitoring...")
                    break
                elif key == ord('r'):
                    print("🔄 Reloading database...")
                    self.load_data()
                    print(f"✅ Database reloaded - {len(self.workers_data)} workers")
                elif key == ord('c'):
                    cv2.destroyAllWindows()
                    self.show_equipment_config_menu()
                    cv2.namedWindow("Track_Safe Enhanced Monitoring")
                elif key == ord('s'):
                    screenshot_path = self.config.LOGS_DIR / f"screenshot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
                    cv2.imwrite(str(screenshot_path), frame)
                    print(f"📸 Screenshot saved: {screenshot_path}")
                    screenshot_counter += 1
                elif key == ord('e'):
                    if EXCEL_AVAILABLE and self.excel:
                        print("📊 Exporting Excel report...")
                        file_path = self.excel.export_daily_report()
                        if file_path:
                            print(f"✅ Excel report exported: {file_path}")
                        else:
                            print("❌ Failed to export Excel report")
                    else:
                        print("❌ Excel integration not available")
        
        except Exception as e:
            print(f"❌ Monitoring error: {e}")
        finally:
            cap.release()
            cv2.destroyAllWindows()
            print("🔚 Monitoring stopped")
        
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
            return "✅ FULL COMPLIANCE", (0, 255, 0)
        
        missing_count = compliance_results['total_missing']
        score = compliance_results['compliance_score']
        
        if compliance_results['missing_high_priority']:
            # High priority items missing - critical
            high_priority_items = compliance_results['missing_high_priority']
            return f"🚨 CRITICAL: Missing {', '.join(high_priority_items)}", (0, 0, 255)
        
        elif score >= 0.7:
            # Mostly compliant
            return f"⚠️ PARTIAL COMPLIANCE ({score:.0%})", (0, 165, 255)
        
        else:
            # Low compliance
            return f"❌ NON-COMPLIANT: {missing_count} items missing", (0, 0, 255)
    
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
            print(f"❌ Error logging worker status: {e}")
    
    def register_new_worker(self):
        """Worker registration with camera capture"""
        print("\n" + "="*60)
        print("👤 WORKER REGISTRATION")
        print("="*60)
        
        # Get worker information
        while True:
            first_name = input("Enter first name: ").strip().title()
            if first_name:
                break
            print("First name is required.")
        
        middle_name = input("Enter middle name (optional): ").strip().title()
        
        while True:
            last_name = input("Enter last name: ").strip().title()
            if last_name:
                break
            print("Last name is required.")
        
        # Display available jobs
        print("\nAvailable job positions:")
        for i, job in enumerate(self.available_jobs, 1):
            print(f"{i}. {job.title()}")
        
        while True:
            try:
                job_choice = int(input("Select job position (1-5): ").strip())
                if 1 <= job_choice <= len(self.available_jobs):
                    job = self.available_jobs[job_choice - 1]
                    break
                else:
                    print("Invalid choice. Please select 1-5.")
            except ValueError:
                print("Please enter a valid number.")
        
        while True:
            try:
                salary = float(input("Enter salary: ").strip())
                if salary > 0:
                    break
                else:
                    print("Salary must be positive.")
            except ValueError:
                print("Please enter a valid salary amount.")
        
        # Create worker data
        if middle_name:
            full_name = f"{first_name}_{middle_name}_{last_name}"
        else:
            full_name = f"{first_name}_{last_name}"
        
        # Check if worker already exists
        worker_exists = any(
            data['full_name'].lower() == full_name.lower() 
            for data in self.workers_data.values()
        )
        
        if worker_exists:
            print(f"❌ Worker with name {full_name.replace('_', ' ')} already exists!")
            input("Press Enter to continue...")
            return
        
        # Generate worker ID
        worker_id = self.generate_worker_id()
        
        # Create worker info
        worker_info = {
            'first_name': first_name,
            'middle_name': middle_name,
            'last_name': last_name,
            'full_name': full_name,
            'salary': salary,
            'job': job,
            'folder': f"{self.database_name}_{full_name}_{worker_id}",
            'registration_date': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        
        print(f"\n📋 Worker Information:")
        print(f"👤 Name: {full_name.replace('_', ' ')}")
        print(f"🆔 ID: {worker_id}")
        print(f"💼 Job: {job.title()}")
        print(f"💰 Salary: ${salary:.2f}")
        
        # Face capture
        print("\n📸 Face capture required...")
        print("Press 'c' to capture face images, 'q' to cancel")
        
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("❌ Could not open camera")
            input("Press Enter to continue...")
            return
        
        face_encodings = []
        capture_count = 0
        required_captures = 5
        
        print(f"📸 Please capture {required_captures} clear face images")
        
        while capture_count < required_captures:
            ret, frame = cap.read()
            if not ret:
                continue
            
            frame = cv2.flip(frame, 1)
            
            # Display capture progress
            cv2.putText(frame, f"Captured: {capture_count}/{required_captures}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(frame, "Press 'c' to capture, 'q' to cancel", 
                       (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            cv2.imshow("Face Capture", frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('c'):
                # Capture face
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                face_locations = face_recognition.face_locations(rgb_frame)
                
                if face_locations:
                    face_encoding = face_recognition.face_encodings(rgb_frame, face_locations)[0]
                    face_encodings.append(face_encoding)
                    capture_count += 1
                    print(f"✅ Face {capture_count} captured successfully")
                else:
                    print("❌ No face detected. Please try again.")
            
            elif key == ord('q'):
                print("❌ Registration cancelled")
                cap.release()
                cv2.destroyAllWindows()
                return
        
        cap.release()
        cv2.destroyAllWindows()
        
        # Save worker to database
        if self.save_worker_to_database(worker_id, worker_info, face_encodings):
            # Update local data
            self.workers_data[worker_id] = worker_info
            self.known_encodings[worker_id] = face_encodings
            
            print(f"\n✅ Worker registered successfully!")
            print(f"🆔 Worker ID: {worker_id}")
            print(f"👤 Name: {full_name.replace('_', ' ')}")
            print(f"📸 Face images: {len(face_encodings)}")
        else:
            print("❌ Failed to save worker to database")
        
        input("Press Enter to continue...")
    
    def list_all_workers(self):
        """List all workers with enhanced display"""
        if not self.workers_data:
            print(f"\n❌ No workers registered in {self.database_name} database yet.")
            return
        
        print(f"\n=== 👥 {self.database_name.upper()} DATABASE - ALL WORKERS ({len(self.workers_data)}) ===")
        print("=" * 100)
        
        for worker_id, data in self.workers_data.items():
            print(f"🆔 Worker ID: {worker_id}")
            print(f"👤 Full Name: {data['full_name'].replace('_', ' ').title()}")
            print(f"💼 Job Position: {data['job'].title()}")
            print(f"💰 Salary: ${data['salary']:.2f}")
            print(f"📅 Registration Date: {data['registration_date']}")
            print(f"📸 Face Images: {len(self.known_encodings.get(worker_id, []))}")
            print("-" * 100)
        
        print(f"📊 Total Workers: {len(self.workers_data)}")
        
        if EXCEL_AVAILABLE:
            choice = input("\nExport workers list to Excel? (y/n): ").lower().strip()
            if choice == 'y' and self.excel:
                file_path = self.excel.export_workers_database()
                if file_path:
                    print(f"✅ Workers exported to Excel: {file_path}")
        
        input("\nPress Enter to continue...")


def main():
    """Main function with enhanced error handling"""
    print("=" * 80)
    print("🛡️ TRACK_SAFE ENHANCED - PROFESSIONAL PPE MONITORING SYSTEM")
    print("=" * 80)
    print("Version 2.0 with Excel Integration")
    print()
    
    # Check dependencies
    missing_deps = []
    
    try:
        import cv2
        import face_recognition
        from ultralytics import YOLO
        print("✅ Core AI libraries available")
    except ImportError as e:
        missing_deps.append(f"Core AI: {e}")
    
    if not EXCEL_AVAILABLE:
        missing_deps.append("Excel integration: pip install pandas openpyxl")
    
    if missing_deps:
        print("\n⚠️ Missing dependencies:")
        for dep in missing_deps:
            print(f"  - {dep}")
        print("\nSome features may be disabled.")
        input("Press Enter to continue...")
    
    try:
        system = EnhancedTrackSafeSystem()
        system.show_main_menu()
        
    except KeyboardInterrupt:
        print("\n🔚 System shutdown by user")
    except Exception as e:
        print(f"❌ System error: {e}")
        input("Press Enter to exit...")

if __name__ == "__main__":
    main()