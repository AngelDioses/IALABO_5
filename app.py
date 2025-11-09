import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from scipy.cluster.hierarchy import dendrogram, linkage
import warnings
import os

# --- Configuración de la Página ---
st.set_page_config(
    page_title="Sistema de Clustering de Estudiantes",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Ignorar advertencias
warnings.simplefilter(action='ignore', category=FutureWarning)

# Definimos la ruta fija de tu archivo
FILE_PATH = r"C:\Users\angel\Desktop\IALABO_5\StudentsPerformance.csv"

# --- Funciones de Machine Learning (Backend) ---
# (Las funciones de ML: preprocess_data, perform_grid_search, etc. 
  
@st.cache_data
def preprocess_data(data):
    features = data.drop(['math score', 'reading score', 'writing score'], axis=1)
    categorical_features = features.select_dtypes(include=['object']).columns
    encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    scaler = StandardScaler()
    encoded_features = encoder.fit_transform(features[categorical_features])
    processed_features = scaler.fit_transform(encoded_features)
    return processed_features, features

def perform_grid_search(X, model_name):
    k_range = range(2, 7)
    best_score = -1
    best_k = 2
    results = []
    for k in k_range:
        if model_name == 'K-Means':
            model = KMeans(n_clusters=k, init='k-means++', n_init=10, random_state=42)
        else:
            model = AgglomerativeClustering(n_clusters=k, linkage='ward')
        labels = model.fit_predict(X)
        score = silhouette_score(X, labels)
        results.append({'k': k, 'silhouette_score': score})
        if score > best_score:
            best_score = score
            best_k = k
    return best_k, pd.DataFrame(results)

def plot_clusters_pca(X, labels, model_name, best_k):
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X)
    df_pca = pd.DataFrame(X_pca, columns=['PC1', 'PC2'])
    df_pca['Cluster'] = labels
    fig, ax = plt.subplots(figsize=(10, 7))
    sns.scatterplot(data=df_pca, x='PC1', y='PC2', hue='Cluster', palette='viridis', alpha=0.8, s=100, ax=ax)
    ax.set_title(f'Visualización de Clústeres con PCA ({model_name}, k={best_k})', fontsize=16)
    ax.set_xlabel('Componente Principal 1')
    ax.set_ylabel('Componente Principal 2')
    ax.grid(True)
    return fig

def plot_dendrogram(X):
    fig, ax = plt.subplots(figsize=(12, 7))
    Z = linkage(X, method='ward')
    dendrogram(Z, ax=ax, truncate_mode='lastp', p=12, show_leaf_counts=True, leaf_rotation=90., leaf_font_size=8.)
    ax.set_title('Dendrograma del Clustering Jerárquico', fontsize=16)
    ax.set_xlabel('Tamaño del Clúster')
    ax.set_ylabel('Distancia (Ward)')
    return fig

# --- Interfaz de la Aplicación (Frontend) ---

st.title("🎓 Sistema de Machine Learning para Clustering de Estudiantes")
st.write("""
Esta aplicación utiliza **aprendizaje no supervisado** para identificar perfiles de estudiantes
basándose en sus características demográficas y de preparación. Los modelos utilizados son
**K-Means** y **Clustering Jerárquico**, ambos considerados de "caja blanca" por su interpretabilidad.
""")

if os.path.exists(FILE_PATH):
    st.sidebar.success(f"Archivo cargado desde: {FILE_PATH}")
    data = pd.read_csv(FILE_PATH)
    
    st.subheader("Vista Previa de los Datos")
    st.dataframe(data.head())
    
    X, features = preprocess_data(data)
    
    st.header("2. Optimización de Hiperparámetros (Grid Search)")
    st.write("""
    Utilizamos la **búsqueda en rejilla (fuerza bruta)** para encontrar el número óptimo de clústeres (`k`).
    Evaluamos cada `k` usando el **Silhouette Score**.
    """)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.info("Resultados para K-Means")
        best_k_kmeans, kmeans_results = perform_grid_search(X, 'K-Means')
        st.dataframe(kmeans_results)
        st.success(f"**Número óptimo de clústeres (k) para K-Means: {best_k_kmeans}**")
        
    with col2:
        st.info("Resultados para Clustering Jerárquico")
        best_k_agglo, agg_results = perform_grid_search(X, 'Agglomerative')
        st.dataframe(agg_results)
        st.success(f"**Número óptimo de clústeres (k) para Jerárquico: {best_k_agglo}**")

    # --- NUEVO: Interpretación del Grid Search ---
    with st.expander("Haz clic aquí para entender qué significan estos números"):
        st.markdown("""
        * **`k`**: Es el número de grupos (clústeres) que probamos.
        * **`silhouette_score`**: Mide qué tan buenos son los grupos (en un rango de -1 a 1).
            * **Cercano a 1**: ¡Perfecto! Los grupos están muy separados y bien definidos.
            * **Cercano a 0**: Pésimo. Los grupos están superpuestos y mezclados.
            * **Negativo**: Los grupos están asignados incorrectamente.
        
        **Tu Resultado (ej. ~0.185):** El mejor score es **muy bajo** (cercano a 0). Esto nos dice que, aunque `k=2` es la "mejor" opción, la calidad de esos 2 grupos es muy pobre. **Los grupos están muy mezclados.**
        """)
    
    st.header("3. Entrenamiento de Modelos y Resultados")
    
    tab1, tab2 = st.tabs(["📊 Modelo K-Means", "🌳 Modelo Clustering Jerárquico"])

    # --- Pestaña K-Means ---
    with tab1:
        st.subheader(f"Resultados de K-Means con k={best_k_kmeans}")
        kmeans = KMeans(n_clusters=best_k_kmeans, init='k-means++', n_init=10, random_state=42)
        kmeans_labels = kmeans.fit_predict(X)
        
        st.write("**Reporte de Métricas de Evaluación:**")
        sil_score = silhouette_score(X, kmeans_labels)
        ch_score = calinski_harabasz_score(X, kmeans_labels)
        db_score = davies_bouldin_score(X, kmeans_labels)
        st.markdown(f"- **Silhouette Score:** `{sil_score:.4f}`")
        st.markdown(f"- **Calinski-Harabasz Index:** `{ch_score:.2f}`")
        st.markdown(f"- **Davies-Bouldin Index:** `{db_score:.4f}`")

        # --- NUEVO: Interpretación de Métricas K-Means ---
        with st.expander("Haz clic para interpretar estas métricas"):
            st.markdown(f"""
            * **Silhouette Score (`{sil_score:.4f}`)**: Como vimos antes, este valor cercano a 0 confirma que los 2 grupos están muy superpuestos.
            * **Calinski-Harabasz (`{ch_score:.2f}`)**: Mide la "densidad" de los grupos (más alto es mejor). Es solo un número de referencia para comparar.
            * **Davies-Bouldin (`{db_score:.4f}`)**: Mide la "similitud" entre grupos (más bajo es mejor, ideal 0). Tu valor (`{db_score:.4f}`) está lejos de 0, lo que **confirma que los grupos se parecen mucho entre sí**.
            """)
        
        st.write("**Visualización de Clústeres (reducido a 2D con PCA):**")
        fig_kmeans = plot_clusters_pca(X, kmeans_labels, 'K-Means', best_k_kmeans)
        st.pyplot(fig_kmeans)

        # --- NUEVO: Interpretación del Gráfico PCA ---
        with st.expander("Haz clic para interpretar este gráfico"):
            st.markdown("""
            Este gráfico es la **prueba visual**. Cada punto es un estudiante. Hemos "aplastado" todas las características (educación de los padres, almuerzo, etc.) en solo 2 dimensiones (PC1 y PC2) para poder verlas.
            
            * **Un resultado ideal:** Verías dos "islas" de colores (una amarilla y una morada) claramente separadas.
            * **Tu resultado:** Ves una **gran nube de puntos donde los colores están totalmente mezclados**.
            
            **Conclusión:** Esto demuestra visualmente lo que las métricas dijeron: es imposible trazar una línea y separar limpiamente a los estudiantes en dos grupos.
            """)
        
    # --- Pestaña Clustering Jerárquico ---
    with tab2:
        st.subheader(f"Resultados de Clustering Jerárquico con k={best_k_agglo}")
        agglo = AgglomerativeClustering(n_clusters=best_k_agglo, linkage='ward')
        agglo_labels = agglo.fit_predict(X)
        
        st.write("**Reporte de Métricas de Evaluación:**")
        sil_score_agglo = silhouette_score(X, agglo_labels)
        ch_score_agglo = calinski_harabasz_score(X, agglo_labels)
        db_score_agglo = davies_bouldin_score(X, agglo_labels)
        st.markdown(f"- **Silhouette Score:** `{sil_score_agglo:.4f}`")
        st.markdown(f"- **Calinski-Harabasz Index:** `{ch_score_agglo:.2f}`")
        st.markdown(f"- **Davies-Bouldin Index:** `{db_score_agglo:.4f}`")
        
        st.write("**Visualización de Clústeres (reducido a 2D con PCA):**")
        fig_agglo = plot_clusters_pca(X, agglo_labels, 'Jerárquico', best_k_agglo)
        st.pyplot(fig_agglo)
        
        st.write("**Dendrograma:**")
        st.warning("El dendrograma muestra la estructura jerárquica completa, antes de seleccionar 'k'.")
        fig_dendro = plot_dendrogram(X)
        st.pyplot(fig_dendro)
        
        # --- NUEVO: Interpretación del Dendrograma ---
        with st.expander("Haz clic para interpretar el Dendrograma"):
            st.markdown("""
            Este gráfico es la "caja blanca" del modelo jerárquico. Se lee de abajo hacia arriba.
            
            Muestra cómo el algoritmo fue uniendo a cada estudiante (en la parte inferior) con sus vecinos más cercanos, formando ramas (clústeres) más y más grandes hasta que todos se unen en un solo grupo (la línea superior).
            
            Es útil para explorar visualmente cuántos grupos "naturales" podrían existir (viendo dónde hacer un "corte" horizontal para decidir el número de clústeres).
            """)

    # --- NUEVO: Conclusión Final ---
    st.header("💡 Conclusión Final del Análisis")
    st.success("""
    **Tu sistema de ML funciona correctamente y ha llegado a una conclusión clave:**
    
    Basándonos *únicamente* en los antecedentes demográficos (educación de los padres, tipo de almuerzo, curso de preparación, etc.), **no es posible encontrar perfiles de estudiantes claros y distintos**. 
    
    Las métricas bajas (Silhouette) y los gráficos superpuestos (PCA) demuestran que la población estudiantil es muy mixta y no se puede segmentar de manera significativa basándose en estas características.
    """)

else:
    st.error(f"Error: No se pudo encontrar el archivo.")
    st.error(f"Verifica que el archivo exista en esta ruta: {FILE_PATH}")
    st.warning("Si moviste el archivo, actualiza la variable 'FILE_PATH' en el código de 'app.py'.")