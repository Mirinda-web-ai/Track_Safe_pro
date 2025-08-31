import os
import json
from pathlib import Path

class TrackSafeConfig:
    def __init__(self):
        # Project paths - auto-detected
        self.PROJECT_DIR = Path(__file__).parent.absolute()
        self.DATA_DIR = self.PROJECT_DIR / "data"
        self.LOGS_DIR = self.PROJECT_DIR / "logs" 
        self.MODELS_DIR = self.PROJECT_DIR / "models"
        self.EXPORTS_DIR = self.PROJECT_DIR / "exports"
        
        # Create directories if they don't exist
        for dir_path in [self.DATA_DIR, self.LOGS_DIR, self.MODELS_DIR, self.EXPORTS_DIR]:
            dir_path.mkdir(exist_ok=True)
        
        # Model paths - auto-detected
        self.PPE_MODEL_PATH = self._find_model_path("Track_Safe_Model.pt")
        self.PERSON_MODEL_PATH = self._find_model_path("yolov8n.pt")
        
        # Safety equipment configuration
        self.SAFETY_EQUIPMENT = {
            'Boot': {'enabled': True, 'priority': 'high', 'class_ids': [0]},
            'Face-Protector': {'enabled': True, 'priority': 'medium', 'class_ids': [1]},
            'Gloves': {'enabled': True, 'priority': 'medium', 'class_ids': [2]},
            'Helmet': {'enabled': True, 'priority': 'high', 'class_ids': [3]},
            'Normal-Glasses': {'enabled': False, 'priority': 'low', 'class_ids': [4]},
            'Safety-Glasses': {'enabled': True, 'priority': 'medium', 'class_ids': [5]},
            'Vest': {'enabled': True, 'priority': 'high', 'class_ids': [6]}
        }
        
        # Class names for YOLO model
        self.CLASS_NAMES = ['Boot', 'Face-Protector', 'Gloves', 'Helmet', 'Normal-Glasses', 'Safety-Glasses', 'Vest']
        
        # Detection parameters
        self.PERSON_CONFIDENCE = 0.25
        self.PPE_CONFIDENCE = 0.3
        self.FACE_RECOGNITION_THRESHOLD = 0.6
        self.OVERLAP_THRESHOLD = 0.2
        
        # Alert settings
        self.ALERT_SETTINGS = {
            'beep_on_violation': True,
            'alert_cooldown_seconds': 5,
            'minimum_detection_frames': 3,
            'beep_interval': 2.0
        }
        
        # Excel export settings
        self.EXCEL_EXPORT_SETTINGS = {
            'auto_open': True,
            'include_charts': True,
            'date_format': '%Y-%m-%d %H:%M:%S'
        }
        
        # Logging settings
        self.LOG_SETTINGS = {
            'log_file': self.LOGS_DIR / 'track_safe_log.csv',
            'log_level': 'INFO',
            'max_log_size_mb': 100,
            'backup_count': 5
        }
        
        # Camera settings
        self.CAMERA_SETTINGS = {
            'camera_index': 0,
            'resolution_width': 1280,
            'resolution_height': 720,
            'width': 1280,
            'height': 720,
            'fps': 30,
            'buffer_size': 1
        }
        
        # Display settings
        self.DISPLAY_SETTINGS = {
            'window_width': 1280,
            'window_height': 720,
            'show_fps': True,
            'show_confidence': True,
            'font_scale': 0.6,
            'line_thickness': 2
        }
    
    def _find_model_path(self, model_name):
        """Search for model file in different paths"""
        search_paths = [
            self.PROJECT_DIR / model_name,
            self.MODELS_DIR / model_name,
            self.PROJECT_DIR / "models" / model_name,
            Path.cwd() / model_name,
        ]
        
        for path in search_paths:
            if path.exists():
                print(f"✓ Found model: {model_name} -> {path}")
                return str(path)
        
        print(f"⚠️  Model not found locally: {model_name} (will download from internet)")
        return model_name
    
    def get_required_equipment(self):
        """Get list of required equipment names"""
        required = []
        for eq_name, eq_config in self.SAFETY_EQUIPMENT.items():
            if eq_config['enabled'] and eq_config['priority'] in ['high', 'medium']:
                required.append(eq_name)
        return required
    
    def get_enabled_equipment(self):
        """Get list of enabled equipment names"""
        enabled = []
        for eq_name, eq_config in self.SAFETY_EQUIPMENT.items():
            if eq_config['enabled']:
                enabled.append(eq_name)
        return enabled
    
    def get_high_priority_equipment(self):
        """Get high priority equipment only"""
        high_priority = []
        for eq_name, eq_config in self.SAFETY_EQUIPMENT.items():
            if eq_config['enabled'] and eq_config['priority'] == 'high':
                high_priority.append(eq_name)
        return high_priority
    
    def get_equipment_class_ids(self, equipment_name):
        """Get class IDs for specific equipment"""
        if equipment_name in self.SAFETY_EQUIPMENT:
            return self.SAFETY_EQUIPMENT[equipment_name]['class_ids']
        return []
    
    def is_equipment_enabled(self, equipment_name):
        """Check if specific equipment is enabled"""
        if equipment_name in self.SAFETY_EQUIPMENT:
            return self.SAFETY_EQUIPMENT[equipment_name]['enabled']
        return False
    
    def get_equipment_priority(self, equipment_name):
        """Get priority level of specific equipment"""
        if equipment_name in self.SAFETY_EQUIPMENT:
            return self.SAFETY_EQUIPMENT[equipment_name]['priority']
        return 'low'
    
    def find_ppe_model(self):
        """Find and return PPE model path"""
        return self.PPE_MODEL_PATH
    
    def find_person_model(self):
        """Find and return person detection model path"""
        return self.PERSON_MODEL_PATH
    
    def get_model_info(self):
        """Get model information for system startup"""
        # Get file sizes
        ppe_size = 0
        person_size = 0
        
        try:
            if os.path.exists(self.PPE_MODEL_PATH):
                ppe_size = os.path.getsize(self.PPE_MODEL_PATH) / (1024 * 1024)  # MB
        except:
            pass
            
        try:
            if os.path.exists(self.PERSON_MODEL_PATH):
                person_size = os.path.getsize(self.PERSON_MODEL_PATH) / (1024 * 1024)  # MB
        except:
            pass
        
        return {
            'ppe_model_path': self.PPE_MODEL_PATH,
            'person_model_path': self.PERSON_MODEL_PATH,
            'class_names': self.CLASS_NAMES,
            'person_confidence': self.PERSON_CONFIDENCE,
            'ppe_confidence': self.PPE_CONFIDENCE,
            'ppe_model': {
                'path': self.PPE_MODEL_PATH,
                'size_mb': ppe_size,
                'classes': len(self.CLASS_NAMES)
            },
            'person_model': {
                'path': self.PERSON_MODEL_PATH,
                'size_mb': person_size,
                'confidence': self.PERSON_CONFIDENCE
            }
        }
    
    def save_custom_config(self, filename="custom_config.json"):
        """Save current settings to file"""
        config_data = {
            'safety_equipment': self.SAFETY_EQUIPMENT,
            'detection_thresholds': {
                'person_confidence': self.PERSON_CONFIDENCE,
                'ppe_confidence': self.PPE_CONFIDENCE,
                'face_recognition_threshold': self.FACE_RECOGNITION_THRESHOLD
            },
            'alert_settings': self.ALERT_SETTINGS,
            'camera_settings': self.CAMERA_SETTINGS
        }
        
        config_file = self.DATA_DIR / filename
        try:
            with open(config_file, 'w', encoding='utf-8') as f:
                json.dump(config_data, f, indent=2, ensure_ascii=False)
            print(f"✓ Configuration saved to: {config_file}")
            return config_file
        except Exception as e:
            print(f"❌ Error saving config: {e}")
            return None

    def load_custom_config(self, filename="custom_config.json"):
        """Load settings from file"""
        config_file = self.DATA_DIR / filename
        if config_file.exists():
            try:
                with open(config_file, 'r', encoding='utf-8') as f:
                    config_data = json.load(f)
                
                # Update current settings
                if 'safety_equipment' in config_data:
                    self.SAFETY_EQUIPMENT.update(config_data['safety_equipment'])
                
                if 'detection_thresholds' in config_data:
                    thresholds = config_data['detection_thresholds']
                    self.PERSON_CONFIDENCE = thresholds.get('person_confidence', self.PERSON_CONFIDENCE)
                    self.PPE_CONFIDENCE = thresholds.get('ppe_confidence', self.PPE_CONFIDENCE)
                    self.FACE_RECOGNITION_THRESHOLD = thresholds.get('face_recognition_threshold', self.FACE_RECOGNITION_THRESHOLD)
                
                if 'alert_settings' in config_data:
                    self.ALERT_SETTINGS.update(config_data['alert_settings'])
                
                if 'camera_settings' in config_data:
                    self.CAMERA_SETTINGS.update(config_data['camera_settings'])
                
                print(f"✓ Configuration loaded from: {config_file}")
                return True
            except Exception as e:
                print(f"❌ Error loading config: {e}")
                return False
        else:
            return False

# Create global config instance
config = TrackSafeConfig()