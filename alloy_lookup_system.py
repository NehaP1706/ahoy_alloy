"""
Alloy Lookup and Prediction System
Handles both composition-based and name/grade-based predictions
"""

import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

class AlloyLookupDatabase:
    """
    Creates a searchable database of known alloys from training data
    """
    
    def __init__(self):
        self.alloy_db = None
        self.sae_grade_db = None
        self.label_encoders = {}
        
    def build_database(self):
        """Build lookup database from all datasets"""
        print("Building alloy lookup database...")
        
        all_alloys = []
        
        # 1. Load Alloys.csv
        try:
            df = pd.read_csv('datasets/Alloys.csv')
            alloys = self._process_alloys_csv(df)
            all_alloys.append(alloys)
            print(f"  ✓ Loaded {len(alloys)} alloys from Alloys.csv")
        except Exception as e:
            print(f"  ✗ Could not load Alloys.csv: {e}")
        
        # 2. Load carbon_steel.csv
        try:
            df = pd.read_csv('datasets/carbon_steel.csv')
            alloys = self._process_steel_csv(df, 'Carbon Steel')
            all_alloys.append(alloys)
            print(f"  ✓ Loaded {len(alloys)} alloys from carbon_steel.csv")
        except Exception as e:
            print(f"  ✗ Could not load carbon_steel.csv: {e}")
        
        # 3. Load stainless_steel.csv
        try:
            df = pd.read_csv('datasets/stainless_steel.csv')
            alloys = self._process_steel_csv(df, 'Stainless Steel')
            all_alloys.append(alloys)
            print(f"  ✓ Loaded {len(alloys)} alloys from stainless_steel.csv")
        except Exception as e:
            print(f"  ✗ Could not load stainless_steel.csv: {e}")
        
        # 4. Load steel_strength.csv
        try:
            df = pd.read_csv('datasets/steel_strength.csv')
            alloys = self._process_steel_strength_csv(df)
            all_alloys.append(alloys)
            print(f"  ✓ Loaded {len(alloys)} alloys from steel_strength.csv")
        except Exception as e:
            print(f"  ✗ Could not load steel_strength.csv: {e}")
        
        # Combine all
        if all_alloys:
            self.alloy_db = pd.concat(all_alloys, ignore_index=True)
            print(f"\n✓ Total alloys in database: {len(self.alloy_db)}")
            
            # Create SAE grade specific lookup
            sae_alloys = self.alloy_db[self.alloy_db['sae_grade'].notna()].copy()
            if len(sae_alloys) > 0:
                self.sae_grade_db = sae_alloys.groupby(['sae_grade', 'condition']).first().reset_index()
                print(f"✓ SAE grade database: {len(self.sae_grade_db)} unique grade-condition pairs")
        else:
            print("✗ No data loaded!")
            
        return self.alloy_db
    
    def _process_alloys_csv(self, df):
        """Process Alloys.csv"""
        result = pd.DataFrame()
        
        # Basic info
        result['alloy_name'] = df['Alloy']
        result['sae_grade'] = None
        result['condition'] = 'Unknown'
        result['alloy_type'] = self._extract_alloy_type(df['Alloy'])
        
        # Properties
        result['tensile_strength_mpa'] = df['Tensile Strength: Ultimate (UTS) (psi)'] * 0.00689476
        result['melting_point'] = df['Melting Completion (Liquidus)']
        result['yield_strength_mpa'] = None
        result['elongation_pct'] = None
        
        # Composition
        elements = ['Al', 'As', 'B', 'C', 'Ca', 'Ce', 'Co', 'Cr', 'Cu', 'Fe', 
                   'La', 'Mg', 'Mn', 'Mo', 'N', 'Nb', 'Ni', 'O', 'P', 'Pb', 
                   'S', 'Se', 'Si', 'Sn', 'Ta', 'Ti', 'V', 'W', 'Zn', 'Zr']
        for elem in elements:
            result[elem] = df[elem].fillna(0)
        
        return result
    
    def _process_steel_csv(self, df, steel_type):
        """Process carbon_steel.csv or stainless_steel.csv"""
        result = pd.DataFrame()
        
        # Basic info
        result['alloy_name'] = df['SAE Grade'] + ' (' + df['Conditions'] + ')'
        result['sae_grade'] = df['SAE Grade']
        result['condition'] = df['Conditions']
        result['alloy_type'] = steel_type
        
        # Properties
        result['tensile_strength_mpa'] = pd.to_numeric(df['UTS (MPa)'], errors='coerce')
        result['yield_strength_mpa'] = pd.to_numeric(df['YS (MPa)'], errors='coerce')
        result['elongation_pct'] = pd.to_numeric(df['Elongation (%)'], errors='coerce')
        result['melting_point'] = None
        
        # Composition (average min/max)
        steel_elements = ['C', 'Mn', 'P', 'S', 'Si', 'Ni', 'Cr', 'Mo', 'Ti']
        for elem in steel_elements:
            min_col = f'{elem} (Min)'
            max_col = f'{elem} (Max)' if elem != 'S' else 'S(Max)'
            if min_col in df.columns and max_col in df.columns:
                result[elem] = (
                    pd.to_numeric(df[min_col], errors='coerce').fillna(0) +
                    pd.to_numeric(df[max_col], errors='coerce').fillna(0)
                ) / 2
        
        # Add nitrogen for stainless
        if 'N' in df.columns:
            result['N'] = pd.to_numeric(df['N'], errors='coerce').fillna(0)
        
        # Fill missing elements
        all_elements = ['Al', 'As', 'B', 'C', 'Ca', 'Ce', 'Co', 'Cr', 'Cu', 'Fe', 
                       'La', 'Mg', 'Mn', 'Mo', 'N', 'Nb', 'Ni', 'O', 'P', 'Pb', 
                       'S', 'Se', 'Si', 'Sn', 'Ta', 'Ti', 'V', 'W', 'Zn', 'Zr']
        for elem in all_elements:
            if elem not in result.columns:
                result[elem] = 0
        
        return result
    
    def _process_steel_strength_csv(self, df):
        """Process steel_strength.csv"""
        result = pd.DataFrame()
        
        # Basic info
        result['alloy_name'] = df['formula']
        result['sae_grade'] = None
        result['condition'] = 'Unknown'
        result['alloy_type'] = 'Steel'
        
        # Properties
        result['tensile_strength_mpa'] = df['tensile strength']
        result['yield_strength_mpa'] = df['yield strength']
        result['elongation_pct'] = df['elongation']
        result['melting_point'] = None
        
        # Composition
        element_mapping = {
            'c': 'C', 'mn': 'Mn', 'si': 'Si', 'cr': 'Cr',
            'ni': 'Ni', 'mo': 'Mo', 'v': 'V', 'n': 'N',
            'nb': 'Nb', 'co': 'Co', 'w': 'W', 'al': 'Al', 'ti': 'Ti'
        }
        
        for old, new in element_mapping.items():
            if old in df.columns:
                result[new] = df[old].fillna(0)
        
        # Fill missing elements
        all_elements = ['Al', 'As', 'B', 'C', 'Ca', 'Ce', 'Co', 'Cr', 'Cu', 'Fe', 
                       'La', 'Mg', 'Mn', 'Mo', 'N', 'Nb', 'Ni', 'O', 'P', 'Pb', 
                       'S', 'Se', 'Si', 'Sn', 'Ta', 'Ti', 'V', 'W', 'Zn', 'Zr']
        for elem in all_elements:
            if elem not in result.columns:
                result[elem] = 0
        
        return result
    
    def _extract_alloy_type(self, names):
        """Extract alloy type from name"""
        types = []
        for name in names:
            name_lower = str(name).lower()
            if 'stainless' in name_lower:
                types.append('Stainless Steel')
            elif 'steel' in name_lower or 'fe' in name_lower:
                types.append('Steel')
            elif 'aluminum' in name_lower or 'al' in name_lower:
                types.append('Aluminum')
            elif 'titanium' in name_lower or 'ti' in name_lower:
                types.append('Titanium')
            elif 'copper' in name_lower or 'cu' in name_lower or 'brass' in name_lower or 'bronze' in name_lower:
                types.append('Copper')
            elif 'nickel' in name_lower or 'inconel' in name_lower:
                types.append('Nickel')
            else:
                types.append('Other')
        return types
    
    def lookup_by_name(self, alloy_name, fuzzy=True):
        """
        Look up alloy by name
        Returns list of matching alloys with compositions and properties
        """
        if self.alloy_db is None:
            return []
        
        # Exact match first
        exact_match = self.alloy_db[
            self.alloy_db['alloy_name'].str.lower() == alloy_name.lower()
        ]
        
        if len(exact_match) > 0:
            return exact_match.to_dict('records')
        
        # Fuzzy match
        if fuzzy:
            fuzzy_match = self.alloy_db[
                self.alloy_db['alloy_name'].str.lower().str.contains(alloy_name.lower(), na=False)
            ]
            if len(fuzzy_match) > 0:
                return fuzzy_match.to_dict('records')
        
        return []
    
    def lookup_by_sae_grade(self, sae_grade, condition=None):
        """
        Look up by SAE grade and optional condition
        """
        if self.alloy_db is None:
            return []
        
        # Filter by SAE grade
        matches = self.alloy_db[
            self.alloy_db['sae_grade'].str.lower() == sae_grade.lower()
        ]
        
        # Further filter by condition if provided
        if condition and len(matches) > 0:
            condition_matches = matches[
                matches['condition'].str.lower() == condition.lower()
            ]
            if len(condition_matches) > 0:
                return condition_matches.to_dict('records')
        
        if len(matches) > 0:
            return matches.to_dict('records')
        
        return []
    
    def get_all_sae_grades(self):
        """Get list of all available SAE grades"""
        if self.alloy_db is None:
            return []
        return sorted(self.alloy_db['sae_grade'].dropna().unique().tolist())
    
    def get_all_conditions(self, sae_grade=None):
        """Get list of all conditions, optionally filtered by SAE grade"""
        if self.alloy_db is None:
            return []
        
        if sae_grade:
            filtered = self.alloy_db[self.alloy_db['sae_grade'] == sae_grade]
            return sorted(filtered['condition'].dropna().unique().tolist())
        
        return sorted(self.alloy_db['condition'].dropna().unique().tolist())
    
    def search_similar_alloys(self, composition_dict, top_n=5):
        """
        Find similar alloys based on composition
        composition_dict: {'C': 0.2, 'Cr': 18, 'Ni': 8, ...}
        """
        if self.alloy_db is None:
            return []
        
        elements = ['Al', 'As', 'B', 'C', 'Ca', 'Ce', 'Co', 'Cr', 'Cu', 'Fe', 
                   'La', 'Mg', 'Mn', 'Mo', 'N', 'Nb', 'Ni', 'O', 'P', 'Pb', 
                   'S', 'Se', 'Si', 'Sn', 'Ta', 'Ti', 'V', 'W', 'Zn', 'Zr']
        
        # Create input vector
        input_comp = np.array([composition_dict.get(elem, 0) for elem in elements])
        
        # Calculate Euclidean distance to all alloys
        distances = []
        for idx, row in self.alloy_db.iterrows():
            db_comp = np.array([row[elem] for elem in elements])
            dist = np.linalg.norm(input_comp - db_comp)
            distances.append({
                'distance': dist,
                'alloy_name': row['alloy_name'],
                'sae_grade': row['sae_grade'],
                'condition': row['condition'],
                'alloy_type': row['alloy_type'],
                'tensile_strength_mpa': row['tensile_strength_mpa'],
                'yield_strength_mpa': row['yield_strength_mpa'],
                'elongation_pct': row['elongation_pct']
            })
        
        # Sort by distance and return top N
        distances.sort(key=lambda x: x['distance'])
        return distances[:top_n]


class HybridAlloyPredictor:
    """
    Hybrid prediction system that handles both composition and name/grade inputs
    """
    
    def __init__(self):
        self.lookup_db = AlloyLookupDatabase()
        self.models = {}
        self.element_columns = ['Al', 'As', 'B', 'C', 'Ca', 'Ce', 'Co', 'Cr', 
                                'Cu', 'Fe', 'La', 'Mg', 'Mn', 'Mo', 'N', 'Nb', 
                                'Ni', 'O', 'P', 'Pb', 'S', 'Se', 'Si', 'Sn', 
                                'Ta', 'Ti', 'V', 'W', 'Zn', 'Zr']
        
    def load_models(self, tensile_path=None, yield_path=None, 
                   elongation_path=None, melting_path=None):
        """Load pre-trained models"""
        print("Loading models...")
        
        if tensile_path:
            try:
                self.models['tensile_strength'] = joblib.load(tensile_path)
                print(f"  ✓ Loaded tensile strength model")
            except Exception as e:
                print(f"  ✗ Could not load tensile model: {e}")
        
        if yield_path:
            try:
                self.models['yield_strength'] = joblib.load(yield_path)
                print(f"  ✓ Loaded yield strength model")
            except Exception as e:
                print(f"  ✗ Could not load yield model: {e}")
        
        if elongation_path:
            try:
                self.models['elongation'] = joblib.load(elongation_path)
                print(f"  ✓ Loaded elongation model")
            except Exception as e:
                print(f"  ✗ Could not load elongation model: {e}")
        
        if melting_path:
            try:
                self.models['melting_point'] = joblib.load(melting_path)
                print(f"  ✓ Loaded melting point model")
            except Exception as e:
                print(f"  ✗ Could not load melting point model: {e}")
    
    def initialize_database(self):
        """Build the lookup database"""
        self.lookup_db.build_database()
    
    def predict_from_composition(self, composition_dict, properties=['all']):
        """
        Predict properties from composition
        composition_dict: {'C': 0.2, 'Cr': 18, 'Ni': 8, ...}
        properties: list of properties to predict or 'all'
        """
        results = {}
        
        if properties == ['all']:
            properties = list(self.models.keys())
        
        for prop in properties:
            if prop in self.models:
                try:
                    # Prepare features specific to this model
                    features = self._prepare_features(composition_dict, prop)
                    prediction = self.models[prop].predict([features])[0]
                    results[prop] = prediction
                except Exception as e:
                    results[prop] = None
                    print(f"Error predicting {prop}: {e}")
            else:
                results[prop] = None
        
        # Add similar alloys
        similar = self.lookup_db.search_similar_alloys(composition_dict, top_n=3)
        results['similar_alloys'] = similar
        
        return results
    
    def predict_from_name(self, alloy_name, fuzzy=True):
        """
        Predict by looking up alloy name
        """
        matches = self.lookup_db.lookup_by_name(alloy_name, fuzzy=fuzzy)
        
        if not matches:
            return {
                'found': False,
                'message': f"No alloy found matching '{alloy_name}'"
            }
        
        if len(matches) > 1:
            return {
                'found': True,
                'multiple_matches': True,
                'matches': matches,
                'message': f"Found {len(matches)} matches. Please be more specific or choose one."
            }
        
        # Single match - return composition and predict ALL properties
        match = matches[0]
        composition = {elem: match[elem] for elem in self.element_columns}
        
        # ALWAYS run predictions for all properties
        predictions = self.predict_from_composition(composition, properties=['all'])
        
        return {
            'found': True,
            'alloy_name': match['alloy_name'],
            'sae_grade': match['sae_grade'],
            'condition': match['condition'],
            'alloy_type': match['alloy_type'],
            'composition': composition,
            'known_properties': {
                'tensile_strength_mpa': match['tensile_strength_mpa'],
                'yield_strength_mpa': match['yield_strength_mpa'],
                'elongation_pct': match['elongation_pct'],
                'melting_point': match['melting_point']
            },
            'predicted_properties': predictions
        }
    
    def predict_from_sae_grade(self, sae_grade, condition=None):
        """
        Predict by SAE grade and condition
        """
        matches = self.lookup_db.lookup_by_sae_grade(sae_grade, condition)
        
        if not matches:
            return {
                'found': False,
                'message': f"No alloy found for SAE {sae_grade}" + 
                          (f" with condition '{condition}'" if condition else "")
            }
        
        if len(matches) > 1 and not condition:
            available_conditions = [m['condition'] for m in matches]
            return {
                'found': True,
                'multiple_conditions': True,
                'sae_grade': sae_grade,
                'available_conditions': available_conditions,
                'message': f"Found {len(matches)} conditions for {sae_grade}. Please specify."
            }
        
        # Use first match or condition-specific match
        match = matches[0]
        composition = {elem: match[elem] for elem in self.element_columns}
        
        # ALWAYS run predictions for all properties
        predictions = self.predict_from_composition(composition, properties=['all'])
        
        return {
            'found': True,
            'alloy_name': match['alloy_name'],
            'sae_grade': match['sae_grade'],
            'condition': match['condition'],
            'alloy_type': match['alloy_type'],
            'composition': composition,
            'known_properties': {
                'tensile_strength_mpa': match['tensile_strength_mpa'],
                'yield_strength_mpa': match['yield_strength_mpa'],
                'elongation_pct': match['elongation_pct'],
                'melting_point': match['melting_point']
            },
            'predicted_properties': predictions
        }
    
    def _prepare_features(self, composition_dict, model_type):
        """Prepare feature vector for specific model prediction"""
        
        if model_type == 'tensile_strength':
            # Tensile: 30 base elements + 8 engineered = 38 features
            features = [
                composition_dict.get('Al', 0),
                composition_dict.get('As', 0),
                composition_dict.get('B', 0),
                composition_dict.get('C', 0),
                composition_dict.get('Ca', 0),
                composition_dict.get('Ce', 0),
                composition_dict.get('Co', 0),
                composition_dict.get('Cr', 0),
                composition_dict.get('Cu', 0),
                composition_dict.get('Fe', 0),
                composition_dict.get('La', 0),
                composition_dict.get('Mg', 0),
                composition_dict.get('Mn', 0),
                composition_dict.get('Mo', 0),
                composition_dict.get('N', 0),
                composition_dict.get('Nb', 0),
                composition_dict.get('Ni', 0),
                composition_dict.get('O', 0),
                composition_dict.get('P', 0),
                composition_dict.get('Pb', 0),
                composition_dict.get('S', 0),
                composition_dict.get('Se', 0),
                composition_dict.get('Si', 0),
                composition_dict.get('Sn', 0),
                composition_dict.get('Ta', 0),
                composition_dict.get('Ti', 0),
                composition_dict.get('V', 0),
                composition_dict.get('W', 0),
                composition_dict.get('Zn', 0),
                composition_dict.get('Zr', 0)
            ]
            
            # Add 8 engineered features
            total_comp = sum(features)
            num_elements = sum(1 for x in features if x > 0)
            carbon_eq = (composition_dict.get('C', 0) + composition_dict.get('Mn', 0) / 6 + 
                        (composition_dict.get('Cr', 0) + composition_dict.get('Mo', 0) + 
                         composition_dict.get('V', 0)) / 5 + 
                        (composition_dict.get('Ni', 0) + composition_dict.get('Cu', 0)) / 15)
            
            features.extend([
                total_comp,
                num_elements,
                carbon_eq,
                1 if composition_dict.get('C', 0) > 0.3 else 0,  # is_high_carbon
                1 if composition_dict.get('Cr', 0) > 10.5 else 0,  # is_stainless
                1 if num_elements >= 5 else 0,  # is_high_alloy
                composition_dict.get('C', 0) / (total_comp + 1e-6) * 100,  # c_pct
                0  # dataset_encoded
            ])
            
            return features
        
        elif model_type == 'yield_strength' or model_type == 'elongation':
            # Yield/Elongation: 14 base elements + 7 engineered = 21 features
            features = [
                composition_dict.get('C', 0),
                composition_dict.get('Mn', 0),
                composition_dict.get('P', 0),
                composition_dict.get('Si', 0),
                composition_dict.get('Ni', 0),
                composition_dict.get('Cr', 0),
                composition_dict.get('Mo', 0),
                composition_dict.get('Ti', 0),
                composition_dict.get('V', 0),
                composition_dict.get('N', 0),
                composition_dict.get('Nb', 0),
                composition_dict.get('Co', 0),
                composition_dict.get('W', 0),
                composition_dict.get('Al', 0)
            ]
            
            # Add 7 engineered features
            total_comp = sum(features)
            num_elements = sum(1 for x in features if x > 0)
            carbon_eq = (composition_dict.get('C', 0) + composition_dict.get('Mn', 0) / 6 + 
                        (composition_dict.get('Cr', 0) + composition_dict.get('Mo', 0) + 
                         composition_dict.get('V', 0)) / 5 + 
                        composition_dict.get('Ni', 0) / 15)
            
            features.extend([
                total_comp,
                num_elements,
                carbon_eq,
                1 if composition_dict.get('C', 0) > 0.3 else 0,  # is_high_carbon
                1 if composition_dict.get('Cr', 0) > 10.5 else 0,  # is_stainless
                1 if num_elements >= 5 else 0,  # is_high_alloy
                0  # dataset_encoded
            ])
            
            return features
        
        elif model_type == 'melting_point':
            # Melting: Same as tensile (30 elements + 8 engineered = 38)
            return self._prepare_features(composition_dict, 'tensile_strength')
        
        else:
            raise ValueError(f"Unknown model type: {model_type}")


# Example usage
if __name__ == "__main__":
    # Initialize system
    predictor = HybridAlloyPredictor()
    
    # Load your trained models
    predictor.load_models(
        tensile_path='models/tensile_strength_model.pkl',
        yield_path='models/yield_strength_model.pkl',
        elongation_path='models/elongation_model.pkl',
        melting_path='models/melting_point_model.pkl'
    )
    
    # Build lookup database
    predictor.initialize_database()
    
    print("\n" + "="*60)
    print("TESTING PREDICTION METHODS")
    print("="*60)
    
    # Test 1: Predict from composition
    print("\n1. Prediction from composition:")
    composition = {'C': 0.08, 'Cr': 18, 'Ni': 8, 'Mn': 2, 'Si': 0.75, 'Fe': 71}
    result = predictor.predict_from_composition(composition)
    print(f"   Tensile Strength: {result.get('tensile_strength', 'N/A')} MPa")
    print(f"   Yield Strength: {result.get('yield_strength', 'N/A')} MPa")
    
    # Test 2: Predict from SAE grade
    print("\n2. Prediction from SAE grade:")
    result = predictor.predict_from_sae_grade('304', condition='Annealed')
    if result['found']:
        print(f"   Found: {result['alloy_name']}")
        print(f"   Predicted Tensile: {result['predicted_properties'].get('tensile_strength', 'N/A')} MPa")
    
    # Test 3: Predict from alloy name
    print("\n3. Prediction from alloy name:")
    result = predictor.predict_from_name('304 Stainless')
    if result['found']:
        print(f"   Found: {result['alloy_name']}")
        print(f"   Composition: C={result['composition']['C']:.2f}%, Cr={result['composition']['Cr']:.2f}%")