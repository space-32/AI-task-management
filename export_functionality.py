"""
Export functionality module for AI-Powered Task Management System.
This module provides functions to export task data and analysis results in various formats.
"""

import streamlit as st
import pandas as pd
from datetime import datetime
from io import BytesIO

def export_data(df, filtered_df=None, include_analysis=False):
    """
    Provides functionality to export task data and analysis results in various formats.
    
    Parameters:
    - df: Main DataFrame with all tasks
    - filtered_df: Currently filtered DataFrame (optional)
    - include_analysis: Whether to include analysis metrics in the export
    """
    st.subheader("📤 Export Data")
    
    # Export options (not in an expander to avoid nesting issues)
    # Choose what to export
    export_selection = st.radio(
        "Select data to export:",
        ["All Tasks", "Currently Filtered Tasks", "Tasks with Analysis"]
    )
    
    # Choose export format
    col1, col2 = st.columns(2)
    
    with col1:
        export_format = st.selectbox(
            "Select export format:",
            ["CSV", "Excel", "JSON"]
        )
    
    with col2:
        file_name = st.text_input(
            "File name (without extension):",
            value="tasks_export"
        )
      # Determine which DataFrame to use
    if export_selection == "All Tasks":
        export_df = df.copy()
        title = "All Tasks"
    elif export_selection == "Currently Filtered Tasks" and filtered_df is not None:
        export_df = filtered_df.copy()
        title = "Filtered Tasks"
    else:
        export_df = df.copy()
        title = "Tasks with Analysis"
    
    # If including analysis, add summary metrics
    if export_selection == "Tasks with Analysis" and include_analysis:
        # Add a sheet with analysis if exporting to Excel
        include_analysis_sheet = (export_format == "Excel")
        
        # Generate analysis data
        analysis_data = {}
        
        # Task counts by priority
        if 'priority' in export_df.columns:
            analysis_data['priority_counts'] = export_df['priority'].value_counts().to_dict()
        
        # Task counts by category  
        if 'category' in export_df.columns:
            analysis_data['category_counts'] = export_df['category'].value_counts().to_dict()
        
        # Task counts by status
        if 'status' in export_df.columns:
            analysis_data['status_counts'] = export_df['status'].value_counts().to_dict()
        
        # Add analysis data for non-Excel formats
        if not include_analysis_sheet:
            # Convert analysis data to DataFrame format for CSV and JSON
            analysis_rows = []
            
            for metric_type, counts in analysis_data.items():
                for category, count in counts.items():
                    analysis_rows.append({
                        'metric_type': metric_type,
                        'category': category,
                        'count': count
                    })
            
            # Create analysis DataFrame
            if analysis_rows:
                analysis_df = pd.DataFrame(analysis_rows)
                
                # Add a separator row
                separator = pd.DataFrame([{col: "---ANALYSIS DATA---" for col in export_df.columns}])
                
                # Combine with main DataFrame
                export_df = pd.concat([export_df, separator, analysis_df], ignore_index=True)
      # Add timestamp
    current_time = datetime.now().strftime("%Y%m%d_%H%M%S")
    file_name = f"{file_name}_{current_time}"
    
    # Download button based on format
    if st.button(f"Download {title} as {export_format}"):
        try:
            if export_format == "CSV":
                # Export to CSV
                csv = export_df.to_csv(index=False)
                
                st.download_button(
                    label="📥 Download CSV File",
                    data=csv,
                    file_name=f"{file_name}.csv",
                    mime="text/csv",
                    key="download-csv"
                )
                st.success(f"CSV export of {len(export_df)} tasks is ready for download!")
            
            elif export_format == "Excel":
                # Export to Excel
                buffer = BytesIO()
                
                with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
                    export_df.to_excel(writer, sheet_name="Tasks", index=False)
                    
                    # Add analysis sheet if selected
                    if export_selection == "Tasks with Analysis" and include_analysis:
                        # Create a dedicated analysis sheet
                        analysis_sheet_data = {}
                        
                        for metric_type, counts in analysis_data.items():
                            # Add a header row
                            metric_name = metric_type.replace('_counts', '').capitalize()
                            analysis_sheet_data[f"{metric_name} Category"] = list(counts.keys())
                            analysis_sheet_data[f"{metric_name} Count"] = list(counts.values())
                        
                        if analysis_sheet_data:
                            pd.DataFrame(analysis_sheet_data).to_excel(
                                writer, sheet_name="Analysis", index=False
                            )
                
                excel_data = buffer.getvalue()
                
                st.download_button(
                    label="📥 Download Excel File",
                    data=excel_data,
                    file_name=f"{file_name}.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    key="download-excel"
                )
                st.success(f"Excel export of {len(export_df)} tasks is ready for download!")
            
            else:  # JSON
                # Export to JSON
                json_str = export_df.to_json(orient="records", date_format="iso")
                
                st.download_button(
                    label="📥 Download JSON File",
                    data=json_str,
                    file_name=f"{file_name}.json",
                    mime="application/json",
                    key="download-json"
                )
                st.success(f"JSON export of {len(export_df)} tasks is ready for download!")
        
        except Exception as e:
            st.error(f"Error during export: {str(e)}")
            st.info("Make sure you have all required packages installed (openpyxl for Excel export).")