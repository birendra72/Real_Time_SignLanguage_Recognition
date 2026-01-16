# Developer Guide - Usage Instructions

## Generated Files

### 1. DEVELOPER_GUIDE.md
- **Format**: Markdown
- **Location**: `DEVELOPER_GUIDE.md`
- **Best for**: Reading in VS Code, GitHub, or any markdown viewer
- **Features**: All diagrams in Mermaid format (requires Mermaid support)

### 2. DEVELOPER_GUIDE.html
- **Format**: HTML with embedded JavaScript
- **Location**: `DEVELOPER_GUIDE.html`
- **Best for**: Viewing in any web browser
- **Features**: 
  - All Mermaid diagrams are automatically rendered
  - Clickable table of contents
  - Professional GitHub-style formatting
  - Code syntax highlighting
  - Fully self-contained (works offline)

## How to View

### Option 1: Open HTML in Browser (Recommended)
Simply double-click `DEVELOPER_GUIDE.html` or open it in your web browser:
- Chrome: `Ctrl + O` → Select file
- Firefox: `Ctrl + O` → Select file
- Edge: `Ctrl + O` → Select file

All diagrams and formatting will be properly displayed.

### Option 2: View Markdown in VS Code
1. Open `DEVELOPER_GUIDE.md` in VS Code
2. Press `Ctrl + Shift + V` to preview
3. Install "Markdown Preview Mermaid Support" extension for diagram rendering

### Option 3: Convert to PDF
You have several options to create a PDF from the HTML file:

#### Method A: Print to PDF from Browser
1. Open `DEVELOPER_GUIDE.html` in Chrome/Edge
2. Press `Ctrl + P` (Print)
3. Select "Save as PDF" as the printer
4. Click "Save"
5. Done! You now have a PDF with all diagrams

#### Method B: Use Python Script (if needed)
Run the provided script:
```bash
python html_to_pdf.py
```
This will attempt to convert the HTML to PDF using available tools.

## Document Contents

The developer guide includes:

1. **System Overview** - Architecture and key technologies
2. **Architecture Diagrams** - Visual system architecture with Mermaid
3. **Execution Flows** - Complete flow diagrams for:
   - Application startup & real-time inference
   - Training pipeline
4. **Module Deep Dive** - Detailed explanations of:
   - Model Architecture (MobileNetLSTM)
   - MediaPipe Processor
   - Real-Time Predictor
   - Dataset Handler
   - Training System
   - UI Layer
5. **Data Flow** - Visual data flow diagrams
6. **System Calls & Dependencies** - External library APIs
7. **Configuration System** - Complete config.yaml documentation
8. **Performance Optimizations** - Tips and benchmarks
9. **Error Handling** - Common errors and solutions
10. **Development Workflow** - Adding features, fine-tuning

## File Sizes
- Markdown: ~48 KB
- HTML: ~58 KB (includes Mermaid.js library references)

## Need Help?
If you encounter any issues viewing the diagrams:
1. Ensure JavaScript is enabled in your browser
2. Check your internet connection (for loading Mermaid.js)
3. Try a different browser
4. Use the "Print to PDF" method to create an offline version

---

**Created**: 2026-01-13  
**For**: Sign Language Recognition System Development Team
