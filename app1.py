import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, OneHotEncoder
# --- CAMBIO: Importamos los nuevos modelos ---
from sklearn.mixture import GaussianMixture
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
import warnings
import os

# --- Configuración de la Página ---
st.set_page_config(
    page_title="Sistema de Clustering (Caja Negra)",
    page_icon="🤖",
    layout="wide",
)

# Ignorar advertencias
warnings.simplefilter(action='ignore', category=FutureWarning)

# Definimos la ruta fija de tu archivo
FILE_PATH = r"C:\Users\angel\Desktop\IALABO_5\StudentsPerformance.csv"

# --- Funciones de Machine Learning (Backend) ---

@st.cache_data
def preprocess_data(data):
    """Preprocesa los datos: elimina notas y aplica One-Hot/Escalado."""
    features = data.drop(['math score', 'reading score', 'writing score'], axis=1)
    categorical_features = features.select_dtypes(include=['object']).columns
    encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    scaler = StandardScaler()
    encoded_features = encoder.fit_transform(features[categorical_features])
    processed_features = scaler.fit_transform(encoded_features)
    return processed_features, features

# --- CAMBIO: La función de Grid Search ahora es para GMM ---
def perform_grid_search_gmm(X):
    """Realiza Grid Search para encontrar el 'n_components' óptimo para GMM."""
    k_range = range(2, 7)
    best_score = -1
    best_k = 2
    results = []
    for k in k_range:
        # Usamos GaussianMixture en lugar de KMeans
        model = GaussianMixture(n_components=k, random_state=42, n_init=10)
        labels = model.fit_predict(X)
        score = silhouette_score(X, labels)
        results.append({'k (componentes)': k, 'silhouette_score': score})
        if score > best_score:
            best_score = score
            best_k = k
    return best_k, pd.DataFrame(results)

# --- CAMBIO: Nueva función para ejecutar DBSCAN ---
def run_dbscan(X, eps, min_samples):
    """Ejecuta el modelo DBSCAN con los parámetros dados."""
    db = DBSCAN(eps=eps, min_samples=min_samples)
    labels = db.fit_predict(X)
    return db, labels

def plot_clusters_pca(X, labels, model_name):
    """Grafica los clústeres usando PCA. (Esta función no necesita cambios)"""
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X)
    df_pca = pd.DataFrame(X_pca, columns=['PC1', 'PC2'])
    df_pca['Cluster'] = labels
    
    fig, ax = plt.subplots(figsize=(10, 7))
    sns.scatterplot(data=df_pca, x='PC1', y='PC2', hue='Cluster', palette='viridis', alpha=0.8, s=100, ax=ax)
    ax.set_title(f'Visualización de Clústeres con PCA ({model_name})', fontsize=16)
    ax.set_xlabel('Componente Principal 1')
    ax.set_ylabel('Componente Principal 2')
    ax.grid(True)
    return fig

# --- Interfaz de la Aplicación (Frontend) ---

# --- CAMBIO: Título y descripción actualizados ---
st.title("🤖 Sistema de ML (Caja Negra) para Clustering")
st.write("""
Esta aplicación utiliza modelos de **caja negra** (Gaussian Mixture y DBSCAN)
para identificar perfiles de estudiantes de forma no supervisada.
""")

if os.path.exists(FILE_PATH):
    st.sidebar.success(f"Archivo cargado desde: {FILE_PATH}")
    data = pd.read_csv(FILE_PATH)
    
    st.subheader("Vista Previa de los Datos")
    st.dataframe(data.head())
    
    X, features = preprocess_data(data)
    
    # --- CAMBIO: La sección de optimización ahora es para GMM y DBSCAN ---
    st.header("2. Optimización y Parámetros del Modelo")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.info("Resultados Grid Search para Gaussian Mixture (GMM)")
        best_k_gmm, gmm_results = perform_grid_search_gmm(X)
        st.dataframe(gmm_results)
        st.success(f"**Número óptimo de componentes (k) para GMM: {best_k_gmm}**")
        
    with col2:
        st.info("Parámetros Interactivos para DBSCAN")
        st.write("DBSCAN no busca 'k', sino que reacciona a la densidad.")
        # Sliders interactivos para DBSCAN
        eps = st.slider("Epsilon (eps): Distancia de vecindad", 0.5, 3.0, 1.5, 0.1)
        min_samples = st.slider("Min. Muestras: Puntos mínimos por clúster", 3, 20, 5, 1)

    with st.expander("Haz clic para entender estos parámetros"):
        st.markdown("""
        * **GMM (Gaussian Mixture):** Buscamos el mejor `k` (n_components) usando `silhouette_score`, similar a K-Means.
        * **DBSCAN:**
            * **`eps`**: Qué tan "cerca" debe estar un punto de otro para ser considerado vecino.
            * **`min_samples`**: Cuántos vecinos necesita un punto para iniciar un clúster.
        
        **Interpretación:** GMM intenta encontrar "campanas de Gauss" en los datos. DBSCAN intenta encontrar "manchas densas" de puntos y marca el resto como "ruido".
        """)
    
    st.header("3. Entrenamiento de Modelos y Resultados")
    
    # --- CAMBIO: Pestañas actualizadas a los nuevos modelos ---
    tab1, tab2 = st.tabs(["📊 Gaussian Mixture (GMM)", "🧬 Density-Based (DBSCAN)"])

    # --- Pestaña GMM ---
    with tab1:
        st.subheader(f"Resultados de GMM con k={best_k_gmm} componentes")
        gmm = GaussianMixture(n_components=best_k_gmm, random_state=42, n_init=10)
        gmm_labels = gmm.fit_predict(X)
        
        st.write("**Reporte de Métricas de Evaluación:**")
        sil_score = silhouette_score(X, gmm_labels)
        ch_score = calinski_harabasz_score(X, gmm_labels)
        db_score = davies_bouldin_score(X, gmm_labels)
        st.markdown(f"- **Silhouette Score:** `{sil_score:.4f}`")
        st.markdown(f"- **Calinski-Harabasz Index:** `{ch_score:.2f}`")
        st.markdown(f"- **Davies-Bouldin Index:** `{db_score:.4f}`")

        with st.expander("Haz clic para interpretar estas métricas"):
            st.markdown(f"""
            GMM es un modelo probabilístico. Un Silhouette Score bajo (como `{sil_score:.4f}`) sigue indicando que los clústeres (componentes gaussianos) están muy superpuestos.
            """)
        
        st.write("**Visualización de Clústeres (reducido a 2D con PCA):**")
        fig_gmm = plot_clusters_pca(X, gmm_labels, f'GMM (k={best_k_gmm})')
        st.pyplot(fig_gmm)

        with st.expander("Haz clic para interpretar este gráfico"):
            st.markdown("""
            Al igual que antes, este gráfico PCA muestra los grupos. Si los colores están muy mezclados, significa que los "componentes" gaussianos que encontró el modelo están superpuestos y no definen grupos claros.
            """)
        
    # --- Pestaña DBSCAN ---
    with tab2:
        st.subheader(f"Resultados de DBSCAN (eps={eps}, min_samples={min_samples})")
        
        dbscan, dbscan_labels = run_dbscan(X, eps, min_samples)
        
        # Calcular el número de clústeres y ruido
        n_clusters_ = len(set(dbscan_labels)) - (1 if -1 in dbscan_labels else 0)
        n_noise_ = list(dbscan_labels).count(-1)
        
        st.info(f"**Número de clústeres encontrados:** {n_clusters_}")
        st.warning(f"**Número de puntos de ruido (anomalías) encontrados:** {n_noise_}")

        
        st.write("**Reporte de Métricas de Evaluación (excluyendo ruido):**")
        
        # IMPORTANTE: Las métricas solo se calculan sobre los puntos que SÍ están en un clúster
        if n_clusters_ > 1:
            X_filtered = X[dbscan_labels != -1]
            labels_filtered = dbscan_labels[dbscan_labels != -1]
            
            sil_score_db = silhouette_score(X_filtered, labels_filtered)
            ch_score_db = calinski_harabasz_score(X_filtered, labels_filtered)
            db_score_db = davies_bouldin_score(X_filtered, labels_filtered)
            
            st.markdown(f"- **Silhouette Score:** `{sil_score_db:.4f}`")
            st.markdown(f"- **Calinski-Harabasz Index:** `{ch_score_db:.2f}`")
            st.markdown(f"- **Davies-Bouldin Index:** `{db_score_db:.4f}`")
        else:
            st.error("No se pueden calcular métricas: se encontró 1 clúster o menos (intenta ajustar 'eps').")
        
        st.write("**Visualización de Clústeres (reducido a 2D con PCA):**")
        fig_dbscan = plot_clusters_pca(X, dbscan_labels, f'DBSCAN')
        st.pyplot(fig_dbscan)
        
        # --- CAMBIO: Interpretación actualizada para DBSCAN ---
        with st.expander("Haz clic para interpretar el gráfico DBSCAN"):
            st.markdown(f"""
            Este gráfico es la salida del modelo de caja negra DBSCAN.
            
            * **Puntos de Colores:** Son los clústeres "densos" que encontró el modelo.
            * **Puntos de Ruido (Clúster -1):** Son los puntos que el modelo considera anomalías o ruido, ya que no pertenecen a ninguna zona densa. En el gráfico, suelen aparecer como un color distinto (ej. morado oscuro).
            
            A diferencia de K-Means, DBSCAN no *fuerza* a cada punto a estar en un clúster. Esto es muy útil para encontrar anomalías.
            """)

    st.header("💡 Conclusión Final del Análisis")
    st.success("""
    **Tu sistema de ML (Caja Negra) funciona.**
    
    Al igual que con los modelos de caja blanca, es probable que los modelos de caja negra también muestren que los datos están muy mezclados (Silhouette bajo, gráficos PCA superpuestos). 
    
    **DBSCAN** es particularmente útil aquí, ya que al mostrar muchos "puntos de ruido" (Clúster -1), confirma que la mayoría de los estudiantes no forman parte de un grupo "denso" o "típico" claro, reforzando la conclusión original.
    """)

else:
    st.error(f"Error: No se pudo encontrar el archivo.")
    st.error(f"Verifica que el archivo exista en esta ruta: {FILE_PATH}")
    st.warning("Si moviste el archivo, actualiza la variable 'FILE_PATH' en el código de 'app.py'.")