"""
Complete Pipeline Runner for Disaster Tweet Classification
Runs both model training and visualization in sequence
"""

import os
import sys
import time
from datetime import datetime

def run_pipeline():
    """Run the complete ML pipeline"""
    print("🚀 DISASTER TWEET CLASSIFICATION - COMPLETE PIPELINE")
    print("=" * 60)
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)
    
    # Step 1: Run model training
    print("\n📊 STEP 1: RUNNING MODEL TRAINING PIPELINE")
    print("-" * 40)
    
    try:
        # Import and run the perfect model
        from perfect_disaster_tweet_model import main as run_models
        
        print("🔄 Training models...")
        start_time = time.time()
        
        results_df = run_models()
        
        training_time = time.time() - start_time
        print(f"✅ Model training completed in {training_time:.1f} seconds")
        print(f"🏆 Best model: {results_df.iloc[0]['Model']} ({results_df.iloc[0]['CV_Accuracy']:.4f})")
        
    except Exception as e:
        print(f"❌ Error in model training: {str(e)}")
        print("⚠️ Continuing with visualization using simulated data...")
    
    # Step 2: Run visualization
    print("\n🎨 STEP 2: GENERATING VISUALIZATIONS")
    print("-" * 40)
    
    try:
        from results_visualization import main as run_visualization
        
        print("🔄 Creating visualizations...")
        viz_start_time = time.time()
        
        run_visualization()
        
        viz_time = time.time() - viz_start_time
        print(f"✅ Visualization completed in {viz_time:.1f} seconds")
        
    except Exception as e:
        print(f"❌ Error in visualization: {str(e)}")
    
    # Summary
    total_time = time.time() - start_time
    print("\n" + "=" * 60)
    print("🎉 PIPELINE EXECUTION COMPLETE!")
    print("=" * 60)
    print(f"Total execution time: {total_time:.1f} seconds")
    print(f"Completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # List generated files
    print("\n📁 GENERATED FILES:")
    print("-" * 20)
    
    expected_files = [
        'perfect_model_results.csv',
        'perfect_disaster_predictions.csv',
        'ensemble_predictions.csv',
        'comprehensive_model_analysis.png',
        'neural_network_analysis.png',
        'prediction_analysis.png',
        'executive_dashboard.png',
        'visualization_summary_report.txt'
    ]
    
    for file in expected_files:
        if os.path.exists(file):
            print(f"✅ {file}")
        else:
            print(f"⚠️ {file} (not found)")
    
    print("\n🎯 NEXT STEPS:")
    print("1. Review the executive_dashboard.png for key insights")
    print("2. Check perfect_model_results.csv for detailed performance metrics")
    print("3. Use perfect_disaster_predictions.csv for Kaggle submission")
    print("4. Analyze neural_network_analysis.png for deep learning insights")
    
    print("\n" + "=" * 60)

if __name__ == "__main__":
    run_pipeline()