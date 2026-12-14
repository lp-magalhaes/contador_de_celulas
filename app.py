import streamlit as st
import cv2
import numpy as np
import pandas as pd
from PIL import Image
from streamlit_drawable_canvas import st_canvas

st.set_page_config(page_title="Analisador de Células Interativo", layout="wide", page_icon="🔬")

st.title("🔬 Contador de Células")
st.write("Processamento automatizado com ferramenta interativa para adicionar células perdidas ou remover falsos positivos. Para adicionar ou remover células clique no centro do local e o sistema realiza o processo automaticamente.")

# Inicializa o estado da sessão para armazenar as células detectadas e editadas
if "dados_imagens" not in st.session_state:
    st.session_state.dados_imagens = {}

def classificar_cor_hsv(matiz):
    if (matiz >= 0 and matiz <= 10) or (matiz >= 160 and matiz <= 180):
        return "Vermelha", (0, 0, 255)
    elif matiz > 10 and matiz <= 34:
        return "Amarela", (0, 255, 255)
    elif matiz > 34 and matiz <= 85:
        return "Verde", (0, 255, 0)
    elif matiz > 85 and matiz <= 130:
        return "Azul", (255, 0, 0)
    else:
        return "Indefinida", (255, 255, 255)

def processar_imagem_automatica(img):
    hls = cv2.cvtColor(img, cv2.COLOR_BGR2HLS)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    canal_l = hls[:, :, 1]
    canal_s = hls[:, :, 2]

    luminosidade_media_hsl = round(float(cv2.mean(canal_l)[0]), 2)
    altura_px, largura_px = img.shape[:2]
    area_total_um2 = 320 * 320
    fator_conversao_area = area_total_um2 / (altura_px * largura_px)

    suavizada = cv2.GaussianBlur(canal_l, (5, 5), 0)
    _, thresh_l = cv2.threshold(suavizada, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, thresh_s = cv2.threshold(canal_s, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thresh = cv2.bitwise_or(thresh_l, thresh_s)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    abertura = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)
    fundo_da_imagem = cv2.dilate(abertura, kernel, iterations=3)

    dist_transform = cv2.distanceTransform(abertura, cv2.DIST_L2, 5)
    _, primeiro_plano_certo = cv2.threshold(dist_transform, 0.35 * dist_transform.max(), 255, 0)
    primeiro_plano_certo = np.uint8(primeiro_plano_certo)
    regiao_desconhecida = cv2.subtract(fundo_da_imagem, primeiro_plano_certo)

    _, marcadores = cv2.connectedComponents(primeiro_plano_certo)
    marcadores = marcadores + 1
    marcadores[regiao_desconhecida == 255] = 0
    marcadores = cv2.watershed(img, marcadores)

    labels_unicos = np.unique(marcadores)
    areas_candidatas = [np.sum(marcadores == l) for l in labels_unicos if l > 1]
    area_minima_involucro = max(20.0, np.median(areas_candidatas) * 0.15) if areas_candidatas else 20.0

    celulas = []
    for label in labels_unicos:
        if label <= 1:
            continue
        area_px = np.sum(marcadores == label)
        if area_px < area_minima_involucro:
            continue

        mascara_celula = np.zeros_like(canal_l)
        mascara_celula[marcadores == label] = 255
        matiz_medio = cv2.mean(hsv[:, :, 0], mask=mascara_celula)[0]
        cor_nome, cor_bgr = classificar_cor_hsv(matiz_medio)

        contornos, _ = cv2.findContours(mascara_celula, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contornos:
            (x, y), raio = cv2.minEnclosingCircle(contornos[0])
            celulas.append({
                "x": float(x),
                "y": float(y),
                "raio": float(raio),
                "cor_nome": cor_nome,
                "cor_bgr": cor_bgr,
                "area_um2": float(area_px * fator_conversao_area)
            })

    return celulas, luminosidade_media_hsl, fator_conversao_area

# Upload de múltiplos arquivos
arquivos_uploaddos = st.file_uploader(
    "Selecione as imagens das células",
    type=["png", "jpg", "jpeg", "tif", "tiff"],
    accept_multiple_files=True
)

if arquivos_uploaddos:
    dados_resumo = []

    for arquivo in arquivos_uploaddos:
        nome_arq = arquivo.name
        file_bytes = np.asarray(bytearray(arquivo.read()), dtype=np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        if img is None:
            st.error(f"Erro ao ler o arquivo: {nome_arq}")
            continue

        # Processa automaticamente apenas na primeira vez que a imagem é carregada
        if nome_arq not in st.session_state.dados_imagens:
            celulas_detectadas, lum_media, fator_area = processar_imagem_automatica(img)
            st.session_state.dados_imagens[nome_arq] = {
                "celulas": celulas_detectadas,
                "luminosidade": lum_media,
                "fator_area": fator_area,
                "ultimo_clique": None
            }

        estado_img = st.session_state.dados_imagens[nome_arq]
        celulas = estado_img["celulas"]

        st.markdown("---")
        st.subheader(f"🔬 Análise: {nome_arq}")

        col_img, col_ctrl = st.columns([3, 1])

        with col_ctrl:
            st.markdown("#### 🛠️ Edição Manual")
            modo_edicao = st.radio(
                "Ação ao clicar na imagem:",
                ["Visualizar apenas", "➕ Adicionar célula", "➖ Excluir célula"],
                key=f"modo_{nome_arq}"
            )

            cor_manual = st.selectbox(
                "Cor para novas células:",
                ["Automática (pelo pixel)", "Vermelha", "Verde", "Amarela", "Azul"],
                key=f"cor_{nome_arq}"
            )

            raio_padrao = int(np.median([c["raio"] for c in celulas])) if celulas else 15
            raio_manual = st.slider(
                "Raio da nova célula (px):",
                min_value=5, max_value=100, value=raio_padrao,
                key=f"raio_{nome_arq}"
            )

            if st.button("🔄 Resetar para contagem automática", key=f"reset_{nome_arq}"):
                celulas_detectadas, lum_media, fator_area = processar_imagem_automatica(img)
                st.session_state.dados_imagens[nome_arq]["celulas"] = celulas_detectadas
                st.session_state.dados_imagens[nome_arq]["ultimo_clique"] = None
                st.rerun()

        # Desenha as células atuais na imagem
        img_marcada = img.copy()
        for c in celulas:
            cv2.circle(img_marcada, (int(c["x"]), int(c["y"])), int(c["raio"]), c["cor_bgr"], 2)

        img_rgb = cv2.cvtColor(img_marcada, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(img_rgb)

        # Redimensionamento proporcional para caber na tela mantendo precisão do clique
        largura_orig, altura_orig = pil_img.size
        largura_exibicao = 700
        escala = largura_orig / largura_exibicao
        altura_exibicao = int(altura_orig / escala)

        with col_img:
            if modo_edicao == "Visualizar apenas":
                st.image(img_rgb, use_container_width=True)
            else:
                st.info(f"Clique diretamente sobre a imagem para **{modo_edicao.lower()}**.")
                canvas_result = st_canvas(
                    fill_color="rgba(255, 255, 255, 0.0)",
                    stroke_width=2,
                    stroke_color="#FFFFFF",
                    background_image=pil_img,
                    update_streamlit=True,
                    height=altura_exibicao,
                    width=largura_exibicao,
                    drawing_mode="point",
                    point_display_radius=3,
                    key=f"canvas_{nome_arq}_{len(celulas)}"
                )

                # Captura novos cliques no canvas
                if canvas_result.json_data is not None:
                    objetos = canvas_result.json_data.get("objects", [])
                    if objetos:
                        ultimo_obj = objetos[-1]
                        clique_x = ultimo_obj["left"] * escala
                        clique_y = ultimo_obj["top"] * escala
                        coord_atual = (round(clique_x, 1), round(clique_y, 1))

                        # Evita reprocessar o mesmo clique
                        if estado_img["ultimo_clique"] != coord_atual:
                            estado_img["ultimo_clique"] = coord_atual

                            if modo_edicao == "➕ Adicionar célula":
                                if cor_manual == "Automática (pelo pixel)":
                                    hsv_img = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
                                    px_x = min(max(int(clique_x), 0), largura_orig - 1)
                                    px_y = min(max(int(clique_y), 0), altura_orig - 1)
                                    matiz_px = hsv_img[px_y, px_x, 0]
                                    cor_nome, cor_bgr = classificar_cor_hsv(matiz_px)
                                else:
                                    mapa_cores = {
                                        "Vermelha": (0, 0, 255),
                                        "Verde": (0, 255, 0),
                                        "Amarela": (0, 255, 255),
                                        "Azul": (255, 0, 0)
                                    }
                                    cor_nome = cor_manual
                                    cor_bgr = mapa_cores[cor_manual]

                                area_nova_um2 = (np.pi * (raio_manual ** 2)) * estado_img["fator_area"]
                                celulas.append({
                                    "x": clique_x,
                                    "y": clique_y,
                                    "raio": float(raio_manual),
                                    "cor_nome": cor_nome,
                                    "cor_bgr": cor_bgr,
                                    "area_um2": float(area_nova_um2)
                                })
                                st.rerun()

                            elif modo_edicao == "➖ Excluir célula":
                                # Procura a célula mais próxima do clique dentro de um raio de tolerância
                                indice_remover = None
                                menor_dist = float("inf")

                                for i, c in enumerate(celulas):
                                    dist = np.hypot(c["x"] - clique_x, c["y"] - clique_y)
                                    if dist <= max(c["raio"] * 1.3, 15) and dist < menor_dist:
                                        menor_dist = dist
                                        indice_remover = i

                                if indice_remover is not None:
                                    celulas.pop(indice_remover)
                                    st.rerun()

        # Recalcula métricas atualizadas
        qtd_vermelhas = sum(1 for c in celulas if c["cor_nome"] == "Vermelha")
        qtd_verdes = sum(1 for c in celulas if c["cor_nome"] == "Verde")
        qtd_amarelas = sum(1 for c in celulas if c["cor_nome"] == "Amarela")
        qtd_azuis = sum(1 for c in celulas if c["cor_nome"] == "Azul")
        total_celulas = qtd_vermelhas + qtd_verdes + qtd_amarelas + qtd_azuis

        areas_um2 = [c["area_um2"] for c in celulas]
        if areas_um2:
            area_media = round(float(np.mean(areas_um2)), 2)
            area_maxima = round(float(np.max(areas_um2)), 2)
            area_minima = round(float(np.min(areas_um2)), 2)
            luminosidade_por_area = round(estado_img["luminosidade"] / sum(areas_um2), 6)
        else:
            area_media, area_maxima, area_minima, luminosidade_por_area = 0.0, 0.0, 0.0, 0.0

        dados_resumo.append({
            "Imagem": nome_arq,
            "Invólucros Vermelhos": qtd_vermelhas,
            "Invólucros Verdes": qtd_verdes,
            "Invólucros Amarelos": qtd_amarelas,
            "Invólucros Azuis": qtd_azuis,
            "Total de Células": total_celulas,
            "Luminosidade Média HSL (L)": estado_img["luminosidade"],
            "Área Média (µm²)": area_media,
            "Área Máxima (µm²)": area_maxima,
            "Área Mínima (µm²)": area_minima,
            "Luminosidade por Área (L/µm²)": luminosidade_por_area
        })

    if dados_resumo:
        st.markdown("---")
        df_resumo = pd.DataFrame(dados_resumo)
        st.write("### 📊 Resultados Analíticos Atualizados")
        st.dataframe(df_resumo, use_container_width=True)

        csv_resumo = df_resumo.to_csv(index=False, sep=";").encode("utf-8")
        st.download_button(
            label="📥 Baixar Relatório Atualizado (CSV)",
            data=csv_resumo,
            file_name="analise_celulas_editada.csv",
            mime="text/csv"
        )
