"""
Streamlit Web Interface for Alloy Property Prediction
Multi-mode interface: Composition, SAE Grade, or Alloy Name
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from alloy_lookup_system import HybridAlloyPredictor

# Page configuration
st.set_page_config(
    page_title="Alloy Property Predictor",
    page_icon="🔬",
    layout="wide"
)

# Initialize session state
if 'predictor' not in st.session_state:
    with st.spinner("Initializing prediction system..."):
        st.session_state.predictor = HybridAlloyPredictor()
        
        # Load models
        st.session_state.predictor.load_models(
            tensile_path='models/tensile_strength_model.pkl',
            yield_path='models/yield_strength_model.pkl',
            elongation_path='models/elongation_model.pkl',
            melting_path='models/melting_point_model.pkl'
        )
        
        # Build database
        st.session_state.predictor.initialize_database()

predictor = st.session_state.predictor

# Header
st.title("🔬 Alloy Property Prediction System")
st.markdown("""
Predict tensile strength, yield strength, elongation, and melting point for metal alloys.  
Choose your input method below based on what information you have available.
""")

# Tabs for different input modes
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Composition Input", 
    "🔢 SAE Grade Lookup", 
    "🔍 Alloy Name Search",
    "📚 Database Browser"
])

# ========== TAB 1: COMPOSITION INPUT ==========
with tab1:
    st.header("Enter Alloy Composition")
    st.markdown("Enter the percentage of each element in your alloy. You can skip elements that aren't present.")
    
    col1, col2, col3 = st.columns(3)
    
    composition = {}
    
    with col1:
        st.subheader("Primary Elements")
        composition['C'] = st.number_input("Carbon (C) %", min_value=0.0, max_value=100.0, value=0.0, step=0.01, format="%.2f")
        composition['Fe'] = st.number_input("Iron (Fe) %", min_value=0.0, max_value=100.0, value=0.0, step=0.1, format="%.2f")
        composition['Cr'] = st.number_input("Chromium (Cr) %", min_value=0.0, max_value=100.0, value=0.0, step=0.1, format="%.2f")
        composition['Ni'] = st.number_input("Nickel (Ni) %", min_value=0.0, max_value=100.0, value=0.0, step=0.1, format="%.2f")
        composition['Mn'] = st.number_input("Manganese (Mn) %", min_value=0.0, max_value=100.0, value=0.0, step=0.1, format="%.2f")
    
    with col2:
        st.subheader("Secondary Elements")
        composition['Si'] = st.number_input("Silicon (Si) %", min_value=0.0, max_value=100.0, value=0.0, step=0.1, format="%.2f")
        composition['Mo'] = st.number_input("Molybdenum (Mo) %", min_value=0.0, max_value=100.0, value=0.0, step=0.1, format="%.2f")
        composition['Al'] = st.number_input("Aluminum (Al) %", min_value=0.0, max_value=100.0, value=0.0, step=0.1, format="%.2f")
        composition['Cu'] = st.number_input("Copper (Cu) %", min_value=0.0, max_value=100.0, value=0.0, step=0.1, format="%.2f")
        composition['Ti'] = st.number_input("Titanium (Ti) %", min_value=0.0, max_value=100.0, value=0.0, step=0.1, format="%.2f")
    
    with col3:
        st.subheader("Trace Elements")
        composition['V'] = st.number_input("Vanadium (V) %", min_value=0.0, max_value=100.0, value=0.0, step=0.01, format="%.2f")
        composition['N'] = st.number_input("Nitrogen (N) %", min_value=0.0, max_value=100.0, value=0.0, step=0.01, format="%.2f")
        composition['Nb'] = st.number_input("Niobium (Nb) %", min_value=0.0, max_value=100.0, value=0.0, step=0.01, format="%.2f")
        composition['W'] = st.number_input("Tungsten (W) %", min_value=0.0, max_value=100.0, value=0.0, step=0.1, format="%.2f")
        composition['Co'] = st.number_input("Cobalt (Co) %", min_value=0.0, max_value=100.0, value=0.0, step=0.1, format="%.2f")
    
    # Calculate total
    total = sum(composition.values())
    
    st.markdown("---")
    col_total, col_btn = st.columns([1, 1])
    
    with col_total:
        if total > 0:
            color = "green" if 95 <= total <= 105 else "orange" if 90 <= total <= 110 else "red"
            st.markdown(f"**Total Composition:** :{color}[{total:.2f}%]")
            if total < 95 or total > 105:
                st.warning("⚠️ Total should be close to 100%")
    
    with col_btn:
        predict_btn = st.button("🚀 Predict Properties", type="primary", use_container_width=True)
    
    if predict_btn and total > 0:
        with st.spinner("Predicting properties..."):
            result = predictor.predict_from_composition(composition)
            
            st.success("✓ Prediction complete!")
            
            # Display results
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                if result.get('tensile_strength'):
                    st.metric("Tensile Strength", f"{result['tensile_strength']:.2f} MPa")
            
            with col2:
                if result.get('yield_strength'):
                    st.metric("Yield Strength", f"{result['yield_strength']:.2f} MPa")
            
            with col3:
                if result.get('elongation'):
                    st.metric("Elongation", f"{result['elongation']:.2f} %")
            
            with col4:
                if result.get('melting_point'):
                    st.metric("Melting Point", f"{result['melting_point']:.2f} °C")
            
            # Similar alloys
            if result.get('similar_alloys'):
                st.markdown("---")
                st.subheader("🔍 Similar Alloys")
                
                similar_df = pd.DataFrame([
                    {
                        'Alloy': a['alloy_name'],
                        'Type': a['alloy_type'],
                        'Tensile (MPa)': f"{a['tensile_strength_mpa']:.1f}" if a['tensile_strength_mpa'] else "N/A",
                        'Similarity': f"{(1 / (1 + a['distance'])):.1%}"
                    }
                    for a in result['similar_alloys'][:5]
                ])
                
                st.dataframe(similar_df, use_container_width=True, hide_index=True)

# ========== TAB 2: SAE GRADE LOOKUP ==========
with tab2:
    st.header("SAE Grade Lookup")
    st.markdown("Enter a standard SAE grade to look up its composition and properties.")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        sae_grade = st.text_input(
            "SAE Grade", 
            placeholder="e.g., 304, 1020, 4140",
            help="Enter the SAE grade designation"
        )
    
    with col2:
        # Get available conditions
        if sae_grade:
            conditions = predictor.lookup_db.get_all_conditions(sae_grade)
            if conditions:
                condition = st.selectbox("Condition", ["Any"] + conditions)
                if condition == "Any":
                    condition = None
            else:
                condition = st.text_input("Condition (optional)", placeholder="e.g., Annealed")
                if not condition:
                    condition = None
        else:
            condition = None
            st.info("Enter SAE grade first")
    
    if st.button("🔍 Look Up", type="primary", use_container_width=True):
        if sae_grade:
            with st.spinner("Searching database..."):
                result = predictor.predict_from_sae_grade(sae_grade, condition)
                
                if not result.get('found'):
                    st.error(result.get('message', 'Not found'))
                elif result.get('multiple_conditions'):
                    st.warning(result.get('message'))
                    st.write("Available conditions:")
                    for cond in result.get('available_conditions', []):
                        st.write(f"• {cond}")
                else:
                    st.success(f"✓ Found: {result['alloy_name']}")
                    
                    # Display info
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.subheader("📋 Alloy Information")
                        st.write(f"**SAE Grade:** {result['sae_grade']}")
                        st.write(f"**Condition:** {result['condition']}")
                        st.write(f"**Type:** {result['alloy_type']}")
                        
                        st.subheader("📝 Composition")
                        comp = result['composition']
                        major = {k: v for k, v in comp.items() if v > 0.01}
                        comp_df = pd.DataFrame([
                            {'Element': k, 'Percentage': f"{v:.2f}%"} 
                            for k, v in sorted(major.items(), key=lambda x: x[1], reverse=True)[:10]
                        ])
                        st.dataframe(comp_df, use_container_width=True, hide_index=True)
                    
                    with col2:
                        st.subheader("📊 Properties")
                        
                        known = result.get('known_properties', {})
                        pred = result.get('predicted_properties', {})
                        
                        # Helper function to check if value is valid
                        def is_valid_value(val):
                            if val is None:
                                return False
                            if isinstance(val, float) and pd.isna(val):
                                return False
                            return True
                        
                        # Create comparison table with clear source indication
                        props_data = []
                        
                        properties = [
                            ('Tensile Strength (MPa)', 'tensile_strength_mpa', 'tensile_strength'),
                            ('Yield Strength (MPa)', 'yield_strength_mpa', 'yield_strength'),
                            ('Elongation (%)', 'elongation_pct', 'elongation'),
                            ('Melting Point (°C)', 'melting_point', 'melting_point')
                        ]
                        
                        for prop_name, known_key, pred_key in properties:
                            known_val = known.get(known_key)
                            pred_val = pred.get(pred_key)
                            
                            # Determine which to show
                            if is_valid_value(known_val):
                                final_value = f"{known_val:.2f} 📚"
                                source = "Database"
                            elif is_valid_value(pred_val):
                                final_value = f"{pred_val:.2f} 🔮"
                                source = "Predicted"
                            else:
                                final_value = "N/A"
                                source = "—"
                            
                            props_data.append({
                                'Property': prop_name,
                                'Value': final_value,
                                'Source': source
                            })
                        
                        if props_data:
                            props_df = pd.DataFrame(props_data)
                            st.dataframe(props_df, use_container_width=True, hide_index=True)
                            
                            st.caption("📚 = Database value | 🔮 = ML Prediction")
        else:
            st.warning("Please enter an SAE grade")

# ========== TAB 3: ALLOY NAME SEARCH ==========
with tab3:
    st.header("Search by Alloy Name")
    st.markdown("Search for an alloy by its common name or designation.")
    
    alloy_name = st.text_input(
        "Alloy Name", 
        placeholder="e.g., 304 Stainless, 6061 Aluminum, Inconel 718",
        help="Enter the alloy name or designation"
    )
    
    fuzzy = st.checkbox("Enable fuzzy search", value=True, help="Find partial matches")
    
    if st.button("🔍 Search", type="primary", use_container_width=True):
        if alloy_name:
            with st.spinner("Searching..."):
                result = predictor.predict_from_name(alloy_name, fuzzy=fuzzy)
                
                if not result.get('found'):
                    st.error(result.get('message', 'Not found'))
                elif result.get('multiple_matches'):
                    st.warning(result.get('message'))
                    
                    matches = result.get('matches', [])
                    st.write("### Found matches:")
                    
                    match_df = pd.DataFrame([
                        {
                            'Alloy': m['alloy_name'],
                            'SAE Grade': m['sae_grade'] or 'N/A',
                            'Condition': m['condition'] or 'N/A',
                            'Type': m['alloy_type']
                        }
                        for m in matches[:10]
                    ])
                    
                    st.dataframe(match_df, use_container_width=True, hide_index=True)
                else:
                    st.success(f"✓ Found: {result['alloy_name']}")
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.subheader("📋 Information")
                        if result.get('sae_grade'):
                            st.write(f"**SAE Grade:** {result['sae_grade']}")
                        st.write(f"**Condition:** {result['condition']}")
                        st.write(f"**Type:** {result['alloy_type']}")
                        
                        st.subheader("📝 Composition")
                        comp = result['composition']
                        major = {k: v for k, v in comp.items() if v > 0.01}
                        
                        # Create pie chart
                        fig = px.pie(
                            values=list(major.values()),
                            names=list(major.keys()),
                            title="Composition Breakdown"
                        )
                        st.plotly_chart(fig, use_container_width=True)
                    
                    with col2:
                        st.subheader("📊 Properties")
                        
                        known = result.get('known_properties', {})
                        pred = result.get('predicted_properties', {})
                        
                        # Helper function to check if value is valid
                        def is_valid_value(val):
                            if val is None:
                                return False
                            if isinstance(val, float) and pd.isna(val):
                                return False
                            return True
                        
                        # Display all properties with icons
                        properties = [
                            ('Tensile Strength', 'tensile_strength_mpa', 'tensile_strength', 'MPa'),
                            ('Yield Strength', 'yield_strength_mpa', 'yield_strength', 'MPa'),
                            ('Elongation', 'elongation_pct', 'elongation', '%'),
                            ('Melting Point', 'melting_point', 'melting_point', '°C')
                        ]
                        
                        for prop_name, known_key, pred_key, unit in properties:
                            known_val = known.get(known_key)
                            pred_val = pred.get(pred_key)
                            
                            if is_valid_value(known_val):
                                # Database value exists
                                st.metric(
                                    f"{prop_name} (Database) 📚", 
                                    f"{known_val:.2f} {unit}"
                                )
                            elif is_valid_value(pred_val):
                                # Only predicted value
                                st.metric(
                                    f"{prop_name} (Predicted) 🔮", 
                                    f"{pred_val:.2f} {unit}"
                                )
                            else:
                                # No value available
                                st.metric(f"{prop_name}", "N/A")
                        
                        st.caption("📚 = Database value | 🔮 = ML Prediction")
        else:
            st.warning("Please enter an alloy name")

# ========== TAB 4: DATABASE BROWSER ==========
with tab4:
    st.header("Browse Alloy Database")
    st.markdown("Explore all available alloys in the database.")
    
    if predictor.lookup_db.alloy_db is not None:
        df = predictor.lookup_db.alloy_db
        
        # Filters
        col1, col2, col3 = st.columns(3)
        
        with col1:
            alloy_types = ['All'] + sorted(df['alloy_type'].unique().tolist())
            selected_type = st.selectbox("Alloy Type", alloy_types)
        
        with col2:
            sae_grades = ['All'] + sorted([g for g in df['sae_grade'].unique() if pd.notna(g)])
            selected_grade = st.selectbox("SAE Grade", sae_grades)
        
        with col3:
            conditions = ['All'] + sorted(df['condition'].unique().tolist())
            selected_condition = st.selectbox("Condition", conditions)
        
        # Apply filters
        filtered_df = df.copy()
        if selected_type != 'All':
            filtered_df = filtered_df[filtered_df['alloy_type'] == selected_type]
        if selected_grade != 'All':
            filtered_df = filtered_df[filtered_df['sae_grade'] == selected_grade]
        if selected_condition != 'All':
            filtered_df = filtered_df[filtered_df['condition'] == selected_condition]
        
        st.write(f"**Showing {len(filtered_df)} alloys**")
        
        # Display table
        display_cols = ['alloy_name', 'sae_grade', 'condition', 'alloy_type', 
                       'tensile_strength_mpa', 'yield_strength_mpa', 'elongation_pct']
        
        display_df = filtered_df[display_cols].copy()
        display_df.columns = ['Alloy', 'SAE Grade', 'Condition', 'Type', 
                             'Tensile (MPa)', 'Yield (MPa)', 'Elongation (%)']
        
        st.dataframe(display_df, use_container_width=True, hide_index=True, height=400)
    else:
        st.error("Database not loaded")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: gray;'>
    <p>🔬 Alloy Property Prediction System | Built for Engineering Students & Manufacturing</p>
</div>
""", unsafe_allow_html=True)