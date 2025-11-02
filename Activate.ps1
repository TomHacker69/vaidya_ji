# ================================
#  Health AI Prototype Setup Script
# ================================
Write-Host "🚀 Setting up Health AI Prototype..."

# Step 1: Create virtual environment
Write-Host "`n🔧 Creating virtual environment..."
python -m venv venv

# Step 2: Activate environment
Write-Host "`n✅ Activating environment..."
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force
. .\venv\Scripts\Activate.ps1

# Step 3: Upgrade pip
Write-Host "`n⬆️ Upgrading pip..."
python -m pip install --upgrade pip

# Step 4: Install dependencies
Write-Host "`n📦 Installing dependencies..."
pip install -r requirements.txt

# Step 5: Generate demo data
Write-Host "`n🧮 Running make_data.py..."
python make_data.py

# Step 6: Train tabular model
Write-Host "`n🤖 Training tabular model..."
python train_tabular.py

# Step 7: Train image model
Write-Host "`n🖼️ Training image model..."
python train_image.py

# Step 8: Launch Streamlit app
Write-Host "`n🌐 Launching Streamlit app..."
streamlit run app.py
