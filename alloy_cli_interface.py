"""
Command-Line Interface for Alloy Property Prediction
Supports multiple input modes: composition, SAE grade, or alloy name
"""

import sys
from alloy_lookup_system import HybridAlloyPredictor

def print_header():
    print("\n" + "="*70)
    print("🔬 ALLOY PROPERTY PREDICTION SYSTEM")
    print("="*70)

def print_menu():
    print("\nChoose input method:")
    print("1. Enter composition (elemental percentages)")
    print("2. Enter SAE grade + condition")
    print("3. Search by alloy name")
    print("4. List available SAE grades")
    print("5. Exit")
    print("-" * 70)

def get_composition_input():
    """Get composition from user"""
    print("\n--- Enter Composition ---")
    print("Enter element percentages (press Enter to skip an element)")
    print("Tip: You don't need to enter all elements, just the major ones")
    
    major_elements = ['C', 'Cr', 'Ni', 'Mn', 'Si', 'Mo', 'Fe', 'Al', 'Cu', 'Ti', 'V', 'N']
    composition = {}
    
    for elem in major_elements:
        while True:
            value = input(f"  {elem} (%): ").strip()
            if value == "":
                break
            try:
                composition[elem] = float(value)
                break
            except ValueError:
                print("    Invalid number. Try again.")
    
    if not composition:
        print("No composition entered!")
        return None
    
    print(f"\n✓ Composition entered: {composition}")
    return composition

def get_sae_grade_input(predictor):
    """Get SAE grade and condition from user"""
    print("\n--- Enter SAE Grade ---")
    
    sae_grade = input("SAE Grade (e.g., 304, 1020, 4140): ").strip()
    if not sae_grade:
        print("No SAE grade entered!")
        return None, None
    
    # Get available conditions for this grade
    conditions = predictor.lookup_db.get_all_conditions(sae_grade)
    
    if conditions:
        print(f"\nAvailable conditions for {sae_grade}:")
        for i, cond in enumerate(conditions, 1):
            print(f"  {i}. {cond}")
        
        choice = input(f"\nSelect condition (1-{len(conditions)}) or press Enter for any: ").strip()
        
        if choice.isdigit() and 1 <= int(choice) <= len(conditions):
            condition = conditions[int(choice) - 1]
        else:
            condition = None
    else:
        condition = input("Condition (e.g., Annealed, Quenched) [optional]: ").strip()
        if not condition:
            condition = None
    
    return sae_grade, condition

def get_alloy_name_input():
    """Get alloy name from user"""
    print("\n--- Search by Alloy Name ---")
    alloy_name = input("Enter alloy name (e.g., '304 Stainless', 'SAE 1020'): ").strip()
    
    if not alloy_name:
        print("No alloy name entered!")
        return None
    
    return alloy_name

def display_results(result, mode):
    """Display prediction results"""
    print("\n" + "="*70)
    print("📊 PREDICTION RESULTS")
    print("="*70)
    
    if mode == 'composition':
        # Results from pure composition input
        print("\n🔮 Predicted Properties:")
        if 'tensile_strength' in result and result['tensile_strength']:
            print(f"  • Tensile Strength: {result['tensile_strength']:.2f} MPa")
        if 'yield_strength' in result and result['yield_strength']:
            print(f"  • Yield Strength: {result['yield_strength']:.2f} MPa")
        if 'elongation' in result and result['elongation']:
            print(f"  • Elongation: {result['elongation']:.2f} %")
        if 'melting_point' in result and result['melting_point']:
            print(f"  • Melting Point: {result['melting_point']:.2f} °C")
        
        # Show similar alloys
        if 'similar_alloys' in result and result['similar_alloys']:
            print("\n🔍 Similar Alloys in Database:")
            for i, alloy in enumerate(result['similar_alloys'][:3], 1):
                print(f"\n  {i}. {alloy['alloy_name']}")
                if alloy['sae_grade']:
                    print(f"     SAE Grade: {alloy['sae_grade']}")
                if alloy['condition']:
                    print(f"     Condition: {alloy['condition']}")
                if alloy['tensile_strength_mpa']:
                    print(f"     Tensile Strength: {alloy['tensile_strength_mpa']:.2f} MPa")
    
    elif mode in ['sae_grade', 'alloy_name']:
        if not result.get('found'):
            print(f"\n❌ {result.get('message', 'Not found')}")
            return
        
        if result.get('multiple_matches') or result.get('multiple_conditions'):
            print(f"\n⚠️  {result.get('message')}")
            if result.get('matches'):
                print("\nAvailable matches:")
                for i, match in enumerate(result['matches'][:5], 1):
                    print(f"  {i}. {match['alloy_name']}")
            elif result.get('available_conditions'):
                print("\nAvailable conditions:")
                for i, cond in enumerate(result['available_conditions'], 1):
                    print(f"  {i}. {cond}")
            return
        
        # Found single match
        print(f"\n✓ Found: {result['alloy_name']}")
        if result.get('sae_grade'):
            print(f"  SAE Grade: {result['sae_grade']}")
        if result.get('condition'):
            print(f"  Condition: {result['condition']}")
        if result.get('alloy_type'):
            print(f"  Type: {result['alloy_type']}")
        
        # Show composition
        print("\n📝 Composition:")
        comp = result['composition']
        major_elems = {k: v for k, v in comp.items() if v > 0.01}
        sorted_elems = sorted(major_elems.items(), key=lambda x: x[1], reverse=True)
        for elem, pct in sorted_elems[:10]:
            print(f"  {elem}: {pct:.2f}%")
        
        # Known properties from database
        known = result.get('known_properties', {})
        if any(v is not None for v in known.values()):
            print("\n📚 Known Properties (from database):")
            if known.get('tensile_strength_mpa'):
                print(f"  • Tensile Strength: {known['tensile_strength_mpa']:.2f} MPa")
            if known.get('yield_strength_mpa'):
                print(f"  • Yield Strength: {known['yield_strength_mpa']:.2f} MPa")
            if known.get('elongation_pct'):
                print(f"  • Elongation: {known['elongation_pct']:.2f} %")
            if known.get('melting_point'):
                print(f"  • Melting Point: {known['melting_point']:.2f} °C")
        
        # Predicted properties
        pred = result.get('predicted_properties', {})
        if pred:
            print("\n🔮 Predicted Properties (from ML model):")
            if 'tensile_strength' in pred and pred['tensile_strength']:
                print(f"  • Tensile Strength: {pred['tensile_strength']:.2f} MPa")
            if 'yield_strength' in pred and pred['yield_strength']:
                print(f"  • Yield Strength: {pred['yield_strength']:.2f} MPa")
            if 'elongation' in pred and pred['elongation']:
                print(f"  • Elongation: {pred['elongation']:.2f} %")
            if 'melting_point' in pred and pred['melting_point']:
                print(f"  • Melting Point: {pred['melting_point']:.2f} °C")
    
    print("\n" + "="*70)

def list_sae_grades(predictor):
    """List all available SAE grades"""
    grades = predictor.lookup_db.get_all_sae_grades()
    
    print("\n" + "="*70)
    print("📋 AVAILABLE SAE GRADES")
    print("="*70)
    
    if not grades:
        print("No SAE grades found in database.")
        return
    
    print(f"\nTotal: {len(grades)} grades\n")
    
    # Group by series
    carbon_steel = [g for g in grades if g and g.startswith('10')]
    alloy_steel = [g for g in grades if g and not g.startswith('10') and g.startswith(('4', '8', '9'))]
    stainless = [g for g in grades if g and g.startswith(('2', '3', '4'))]
    
    if carbon_steel:
        print("Carbon Steel (10XX series):")
        for grade in sorted(carbon_steel)[:20]:
            print(f"  • {grade}")
    
    if alloy_steel:
        print("\nAlloy Steel (4XXX, 8XXX series):")
        for grade in sorted(alloy_steel)[:20]:
            print(f"  • {grade}")
    
    if stainless:
        print("\nStainless Steel (200, 300, 400 series):")
        for grade in sorted(stainless)[:20]:
            print(f"  • {grade}")
    
    print("\n" + "="*70)

def main():
    """Main CLI loop"""
    print_header()
    print("\nInitializing prediction system...")
    
    # Initialize predictor
    predictor = HybridAlloyPredictor()
    
    # Load models (update paths to your actual model files)
    print("\nLoading ML models...")
    predictor.load_models(
        tensile_path='tensile_strength_model.pkl',
        yield_path='yield_strength_model.pkl',
        elongation_path='elongation_model.pkl',
        melting_path='melting_point_model.pkl'
    )
    
    # Build database
    print("\nBuilding alloy database...")
    predictor.initialize_database()
    
    print("\n✓ System ready!")
    
    # Main loop
    while True:
        print_menu()
        choice = input("Enter choice (1-5): ").strip()
        
        if choice == '1':
            # Composition input
            composition = get_composition_input()
            if composition:
                result = predictor.predict_from_composition(composition)
                display_results(result, 'composition')
        
        elif choice == '2':
            # SAE grade input
            sae_grade, condition = get_sae_grade_input(predictor)
            if sae_grade:
                result = predictor.predict_from_sae_grade(sae_grade, condition)
                display_results(result, 'sae_grade')
        
        elif choice == '3':
            # Alloy name search
            alloy_name = get_alloy_name_input()
            if alloy_name:
                result = predictor.predict_from_name(alloy_name)
                display_results(result, 'alloy_name')
        
        elif choice == '4':
            # List SAE grades
            list_sae_grades(predictor)
        
        elif choice == '5':
            print("\n👋 Thank you for using the Alloy Prediction System!")
            sys.exit(0)
        
        else:
            print("\n❌ Invalid choice. Please enter 1-5.")
        
        input("\nPress Enter to continue...")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n👋 Goodbye!")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)