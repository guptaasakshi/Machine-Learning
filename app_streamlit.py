"""
Neural Style Transfer Web App
Streamlit interactive UI for NST with real-time preview
"""

import streamlit as st
import torch
import numpy as np
from PIL import Image
import os
from pathlib import Path
import tempfile
from nst_core import NeuralStyleTransfer, load_image, save_image, create_comparison

# ============================================================================
# PAGE CONFIGURATION
# ============================================================================

st.set_page_config(
    page_title="Neural Style Transfer 🎨",
    page_icon="🎨",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main {
        padding: 0rem 1rem;
    }
    .stTabs [data-baseweb="tab-list"] button [data-testid="stMarkdownContainer"] p {
        font-size: 1.2rem;
    }
    h1 {
        color: #FF6B6B;
        text-align: center;
        padding: 20px 0;
    }
    h2 {
        color: #4ECDC4;
        border-bottom: 2px solid #4ECDC4;
        padding-bottom: 10px;
    }
    .info-box {
        background-color: #f0f2f6;
        padding: 15px;
        border-radius: 8px;
        margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# SESSION STATE INITIALIZATION
# ============================================================================

if "nst_model" not in st.session_state:
    with st.spinner("🔄 Loading VGG19 Model..."):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        st.session_state.nst_model = NeuralStyleTransfer(device=device)
        st.session_state.device = device

if "current_result" not in st.session_state:
    st.session_state.current_result = None

if "losses_history" not in st.session_state:
    st.session_state.losses_history = None

# ============================================================================
# HEADER
# ============================================================================

st.markdown("# 🎨 Neural Style Transfer")
st.markdown("""
**Transform your photos with the artistic style of famous paintings!**  
Powered by Deep Learning (VGG19 + PyTorch)
""")

# ============================================================================
# SIDEBAR - CONFIGURATION
# ============================================================================

with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    
    # Device info
    device_text = "🟢 GPU Available" if torch.cuda.is_available() else "🟡 Using CPU (Slower)"
    st.metric("Device", device_text)
    
    st.divider()
    
    # Optimization parameters
    st.markdown("### Optimization Settings")
    
    steps = st.slider(
        "Number of Optimization Steps",
        min_value=50,
        max_value=500,
        value=300,
        step=50,
        help="More steps = better quality but slower"
    )
    
    learning_rate = st.select_slider(
        "Learning Rate",
        options=[0.001, 0.002, 0.003, 0.005, 0.01],
        value=0.003,
        help="Speed of optimization"
    )
    
    content_weight = st.slider(
        "Content Weight",
        min_value=0.1,
        max_value=10.0,
        value=1.0,
        step=0.1,
        help="Higher = preserve more content structure"
    )
    
    style_weight = st.slider(
        "Style Weight",
        min_value=100,
        max_value=2000,
        value=1000,
        step=100,
        help="Higher = apply more style texture"
    )
    
    st.divider()
    
    # Info
    st.markdown("### ℹ️ Tips")
    st.info("""
    - **GPU**: ~2-5 sec per step
    - **CPU**: ~10-30 sec per step
    - **Quality**: 300 steps is good balance
    - **Memory**: Reduce steps if OOM
    """)

# ============================================================================
# MAIN TABS
# ============================================================================

tab1, tab2, tab3, tab4 = st.tabs([
    "🎯 Single Style",
    "🎨 Multi-Style Blend",
    "🎬 Video Style",
    "📚 Guide & Examples"
])

# ============================================================================
# TAB 1: SINGLE STYLE TRANSFER
# ============================================================================

with tab1:
    st.markdown("## Single Style Transfer")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("### 📷 Content Image")
        content_file = st.file_uploader(
            "Upload Content Image",
            type=["jpg", "jpeg", "png"],
            key="content_single",
            label_visibility="collapsed"
        )
        
        if content_file:
            content_img = Image.open(content_file)
            st.image(content_img, use_column_width=True, caption="Your Photo")
    
    with col2:
        st.markdown("### 🎭 Style Image")
        style_file = st.file_uploader(
            "Upload Style Image",
            type=["jpg", "jpeg", "png"],
            key="style_single",
            label_visibility="collapsed"
        )
        
        if style_file:
            style_img = Image.open(style_file)
            st.image(style_img, use_column_width=True, caption="Artistic Style")
    
    with col3:
        st.markdown("### 🖼️ Result Preview")
        if st.session_state.current_result:
            st.image(st.session_state.current_result, use_column_width=True, caption="Styled Output")
        else:
            st.info("Result will appear here")
    
    # Generate button
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        if st.button("🚀 Generate Styled Image", use_container_width=True, key="btn_single"):
            if content_file and style_file:
                
                # Save temporary files
                with tempfile.TemporaryDirectory() as tmpdir:
                    content_path = os.path.join(tmpdir, "content.jpg")
                    style_path = os.path.join(tmpdir, "style.jpg")
                    
                    Image.open(content_file).save(content_path)
                    Image.open(style_file).save(style_path)
                    
                    # Stylize
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    
                    try:
                        status_text.text("🔄 Processing...")
                        
                        result, losses = st.session_state.nst_model.stylize(
                            content_path,
                            style_path,
                            steps=steps,
                            learning_rate=learning_rate,
                            content_weight=content_weight,
                            style_weight=style_weight
                        )
                        
                        st.session_state.current_result = result
                        st.session_state.losses_history = losses
                        
                        status_text.success("✅ Stylization Complete!")
                        progress_bar.progress(100)
                        
                        st.rerun()
                        
                    except Exception as e:
                        status_text.error(f"❌ Error: {str(e)}")
            else:
                st.error("Please upload both content and style images")
    
    # Download button
    if st.session_state.current_result:
        st.divider()
        st.markdown("### 💾 Download & Share")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            # Download result
            result_bytes = None
            from io import BytesIO
            img_io = BytesIO()
            st.session_state.current_result.save(img_io, format='PNG')
            img_io.seek(0)
            
            st.download_button(
                label="⬇️ Download Result (PNG)",
                data=img_io,
                file_name="styled_image.png",
                mime="image/png",
                use_container_width=True
            )
        
        # Loss graph
        if st.session_state.losses_history:
            st.divider()
            st.markdown("### 📊 Loss History")
            
            import matplotlib.pyplot as plt
            
            fig, axes = plt.subplots(1, 3, figsize=(15, 3))
            
            losses = st.session_state.losses_history
            
            axes[0].plot(losses['total'], color='#FF6B6B', linewidth=2)
            axes[0].set_title('Total Loss')
            axes[0].set_xlabel('Step')
            axes[0].grid(True, alpha=0.3)
            
            axes[1].plot(losses['content'], color='#4ECDC4', linewidth=2)
            axes[1].set_title('Content Loss')
            axes[1].set_xlabel('Step')
            axes[1].grid(True, alpha=0.3)
            
            axes[2].plot(losses['style'], color='#95E1D3', linewidth=2)
            axes[2].set_title('Style Loss')
            axes[2].set_xlabel('Step')
            axes[2].grid(True, alpha=0.3)
            
            plt.tight_layout()
            st.pyplot(fig)

# ============================================================================
# TAB 2: MULTI-STYLE BLENDING
# ============================================================================

with tab2:
    st.markdown("## Multi-Style Blending")
    st.info("Combine multiple artistic styles on one image!")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 📷 Content Image")
        content_file_multi = st.file_uploader(
            "Upload Content Image",
            type=["jpg", "jpeg", "png"],
            key="content_multi",
            label_visibility="collapsed"
        )
        
        if content_file_multi:
            st.image(Image.open(content_file_multi), use_column_width=True, caption="Your Photo")
    
    with col2:
        st.markdown("### 🎨 Style Images")
        st.write("Upload 2-3 style images")
    
    # Style file uploaders
    style_files_multi = []
    style_weights_multi = []
    
    num_styles = st.slider("Number of Styles", 2, 3, 2)
    
    for i in range(num_styles):
        col1, col2 = st.columns([3, 1])
        
        with col1:
            style_file = st.file_uploader(
                f"Style {i+1}",
                type=["jpg", "jpeg", "png"],
                key=f"style_multi_{i}",
                label_visibility="collapsed"
            )
            style_files_multi.append(style_file)
        
        with col2:
            weight = st.slider(
                f"Weight {i+1}",
                0.0,
                1.0,
                1.0 / num_styles,
                key=f"weight_multi_{i}",
                label_visibility="collapsed"
            )
            style_weights_multi.append(weight)
    
    # Display selected styles
    cols = st.columns(num_styles)
    for i, (col, style_file) in enumerate(zip(cols, style_files_multi)):
        if style_file:
            with col:
                st.image(Image.open(style_file), use_column_width=True, caption=f"Style {i+1}")
    
    # Generate button
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        if st.button("🚀 Blend Styles", use_container_width=True):
            if content_file_multi and all(style_files_multi):
                with tempfile.TemporaryDirectory() as tmpdir:
                    content_path = os.path.join(tmpdir, "content.jpg")
                    Image.open(content_file_multi).save(content_path)
                    
                    style_paths = []
                    for i, style_file in enumerate(style_files_multi):
                        style_path = os.path.join(tmpdir, f"style_{i}.jpg")
                        Image.open(style_file).save(style_path)
                        style_paths.append(style_path)
                    
                    try:
                        status_text = st.empty()
                        status_text.text("🔄 Blending styles...")
                        
                        result = st.session_state.nst_model.blend_styles(
                            content_path,
                            style_paths,
                            style_weights=style_weights_multi,
                            steps=steps,
                            learning_rate=learning_rate
                        )
                        
                        st.session_state.current_result = result
                        
                        col1, col2, col3 = st.columns([1, 2, 1])
                        with col2:
                            st.success("✅ Blending Complete!")
                        
                        st.image(result, use_column_width=True, caption="Multi-Style Result")
                        
                        # Download
                        img_io = BytesIO()
                        result.save(img_io, format='PNG')
                        img_io.seek(0)
                        
                        st.download_button(
                            label="⬇️ Download Blended Image",
                            data=img_io,
                            file_name="multi_style_result.png",
                            mime="image/png",
                            use_container_width=True
                        )
                        
                    except Exception as e:
                        st.error(f"❌ Error: {str(e)}")
            else:
                st.error("Please upload content and all style images")

# ============================================================================
# TAB 3: VIDEO STYLE TRANSFER
# ============================================================================

with tab3:
    st.markdown("## 🎬 Video Style Transfer")
    st.warning("⚠️ Video processing is slower. Start with short clips (10-30 frames)!")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 🎥 Video File")
        video_file = st.file_uploader(
            "Upload Video (MP4, MOV, AVI)",
            type=["mp4", "mov", "avi"],
            label_visibility="collapsed"
        )
        
        if video_file:
            st.video(video_file)
    
    with col2:
        st.markdown("### 🎭 Style Image")
        style_file_video = st.file_uploader(
            "Upload Style Image",
            type=["jpg", "jpeg", "png"],
            key="style_video",
            label_visibility="collapsed"
        )
        
        if style_file_video:
            st.image(Image.open(style_file_video), use_column_width=True, caption="Style")
    
    # Video settings
    st.markdown("### ⚙️ Video Settings")
    
    col1, col2 = st.columns(2)
    
    with col1:
        video_steps = st.slider(
            "Steps per Frame",
            10,
            100,
            30,
            help="More steps = better quality, much slower"
        )
    
    with col2:
        skip_frames = st.slider(
            "Process Every N Frames",
            1,
            5,
            1,
            help="Skip frames to speed up. 1 = all frames"
        )
    
    # Generate button
    if st.button("🚀 Stylize Video", use_container_width=True):
        if video_file and style_file_video:
            st.info("📽️ Processing video... This may take several minutes!")
            
            with tempfile.TemporaryDirectory() as tmpdir:
                video_path = os.path.join(tmpdir, "input.mp4")
                style_path = os.path.join(tmpdir, "style.jpg")
                output_path = os.path.join(tmpdir, "output.mp4")
                
                # Save files
                with open(video_path, "wb") as f:
                    f.write(video_file.getbuffer())
                Image.open(style_file_video).save(style_path)
                
                try:
                    progress = st.progress(0)
                    status = st.empty()
                    
                    status.text("🎬 Starting video processing...")
                    
                    st.session_state.nst_model.stylize_video(
                        video_path,
                        style_path,
                        output_path=output_path,
                        steps=video_steps
                    )
                    
                    status.success("✅ Video processing complete!")
                    progress.progress(100)
                    
                    # Display output
                    with open(output_path, "rb") as f:
                        st.video(f.read())
                    
                    # Download
                    with open(output_path, "rb") as f:
                        st.download_button(
                            label="⬇️ Download Styled Video",
                            data=f,
                            file_name="styled_video.mp4",
                            mime="video/mp4",
                            use_container_width=True
                        )
                
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")
        else:
            st.error("Please upload both video and style image")

# ============================================================================
# TAB 4: GUIDE & EXAMPLES
# ============================================================================

with tab4:
    st.markdown("## 📚 Guide & Examples")
    
    tab_guide1, tab_guide2, tab_guide3 = st.tabs([
        "🎓 How It Works",
        "💡 Tips & Tricks",
        "🖼️ Example Styles"
    ])
    
    with tab_guide1:
        st.markdown("""
        ### 🧠 Neural Style Transfer Explained
        
        **What is NST?**
        
        Neural Style Transfer uses deep learning to:
        1. Extract the **artistic style** from one image (texture, colors, brush strokes)
        2. Apply that style to another image while **preserving its content**
        3. Create a new artistic interpretation
        
        **How does it work?**
        
        ```
        1. Load pre-trained CNN (VGG19)
        2. Extract content features from your photo
        3. Extract style features from artistic image
        4. Generate new image that matches both
        5. Optimize using gradient descent
        ```
        
        **Key Concepts:**
        
        - **Content Loss**: Ensures output looks similar to your input
        - **Style Loss**: Uses Gram matrices to capture texture patterns
        - **Gram Matrix**: Measures correlation between features (captures style)
        
        **Why VGG19?**
        
        - Pre-trained on ImageNet (knows image features)
        - Deep enough to capture both texture and content
        - Proven to work well for NST
        
        ### ⚡ Performance Tips
        
        - **GPU**: 2-5 seconds per optimization step
        - **CPU**: 10-30 seconds per optimization step
        - Start with 100-200 steps for quick preview
        - Use 300-500 steps for quality results
        """)
    
    with tab_guide2:
        st.markdown("""
        ### 💡 Tips for Best Results
        
        **Content Image:**
        - Portrait or landscape photos work best
        - Clear subjects with good composition
        - Well-lit images (not too dark or bright)
        - Size: 400x600 px is ideal
        
        **Style Image:**
        - Famous paintings (Van Gogh, Picasso, etc.)
        - Artistic photos or drawings
        - Should have distinctive texture/colors
        - Size doesn't matter much (will be resized)
        
        **Optimization Settings:**
        
        | Setting | Effect |
        |---------|--------|
        | More Steps | Better quality, slower |
        | Higher Learning Rate | Faster but less stable |
        | Higher Content Weight | More original image visible |
        | Higher Style Weight | Stronger artistic effect |
        
        **Common Issues & Solutions:**
        
        ❌ **Result too blurry** → Increase content weight, reduce style weight
        
        ❌ **Not enough style applied** → Increase style weight, more steps
        
        ❌ **Runs out of memory (OOM)** → Reduce image size, reduce steps
        
        ❌ **Too slow** → Use fewer steps, smaller images, GPU if available
        
        ### 🎨 Creative Combinations
        
        - Portrait + Van Gogh → Impressionist portrait
        - Landscape + Japanese art → Oriental landscape
        - Urban photo + Graffiti → Modern street art
        - Selfie + Anime style → Anime version of you
        """)
    
    with tab_guide3:
        st.markdown("""
        ### 🖼️ Popular Style Examples
        
        **Impressionist:**
        - Van Gogh - Starry Night
        - Monet - Water Lilies
        - Renoir - Dance at Bougival
        
        **Modern/Abstract:**
        - Picasso - Cubist works
        - Kandinsky - Abstract compositions
        - Mondrian - Grid compositions
        
        **Asian Art:**
        - Japanese ukiyo-e prints
        - Chinese ink paintings
        - Thai temple art
        
        **Digital/Modern:**
        - Comic book styles
        - Anime character art
        - Digital painting techniques
        - Graffiti and street art
        
        ### 📖 Learn More
        
        - **Original Paper**: *A Neural Algorithm of Artistic Style*
          (Gatys et al., 2015)
        
        - **Code Repo**: GitHub neural-style-transfer implementations
        
        - **Try Online**: Various NST web apps available
        
        - **Advanced**: Fast NST using feed-forward networks
        """)
    
    # Footer
    st.divider()
    st.markdown("""
    <div style='text-align: center; color: #888; margin-top: 30px;'>
    Built with ❤️ using PyTorch & Streamlit  
    <br>
    Neural Style Transfer - Transform your images with deep learning
    </div>
    """, unsafe_allow_html=True)

