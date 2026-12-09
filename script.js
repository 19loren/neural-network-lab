let dataset = null;
let model = null;
let sampleIndex = 0;
let trainingLosses = [];
let isTraining = false;

let testedCount = 0;
let correctCount = 0;
let errorCount = 0;
let accuracyHistory = [];

const trainButton = document.getElementById("train-btn");
const classifyButton = document.getElementById("classify-btn");
const resetTestsButton = document.getElementById("reset-tests-btn");

const accuracyDisplay = document.getElementById("accuracy");
const lossDisplay = document.getElementById("loss");
const digitDisplay = document.getElementById("digit-display");
const networkDisplay = document.getElementById("network-display");
const predictionDisplay = document.getElementById("prediction");
const chartDisplay = document.getElementById("training-chart");

const testCountDisplay = document.getElementById("test-count");
const correctCountDisplay = document.getElementById("correct-count");
const errorCountDisplay = document.getElementById("error-count");
const cumulativeAccuracyDisplay = document.getElementById("cumulative-accuracy");
const testChartDisplay = document.getElementById("test-progress-chart");

// variaveis do desafio nao supervisionado
let somData = null;
let somModel = null;
let somTraining = false;
let selectedSomCell = null;
let somTrainingStart = null;
let somExperiments = [];
let selectedSomExperiment = null;
let somNutrientFilter = "principais";
let somSelectedNutrients = [];

// criar canvas
function createChartCanvas(container, chartHeight) {
    const canvas = document.createElement("canvas");
    const styles = window.getComputedStyle(container);
    const paddingLeft = parseFloat(styles.paddingLeft) || 0;
    const paddingRight = parseFloat(styles.paddingRight) || 0;
    const width = Math.max(1, container.clientWidth - paddingLeft - paddingRight);
    const pixelRatio = Math.min(window.devicePixelRatio || 1, 3);

    canvas.width = Math.round(width * pixelRatio);
    canvas.height = Math.round(chartHeight * pixelRatio);
    canvas.style.width = "100%";
    canvas.style.setProperty("height", chartHeight + "px", "important");
    canvas.style.display = "block";

    const ctx = canvas.getContext("2d");
    ctx.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);
    container.innerHTML = "";
    container.appendChild(canvas);

    return { canvas, ctx, width, height: chartHeight };
}

// carregar base de dados do desafio supervisionado
async function loadDataset() {
    try {
        predictionDisplay.textContent = "Carregando base de dados...";
        const response = await fetch("./data/digits.json");

        if (!response.ok) {
            throw new Error("Nao foi possivel carregar digits.json.");
        }

        dataset = await response.json();

        if (!dataset.X_train || !dataset.y_train || !dataset.X_test || !dataset.y_test) {
            throw new Error("A estrutura da base de dados esta incorreta.");
        }

        sampleIndex = 0;
        showDigit();
        updateArchitecture();
        updateTestMetrics();
        drawTestChart();

        predictionDisplay.textContent =
            "Base carregada! Configure os parametros e treine a rede.";
        trainButton.disabled = false;
    } catch (error) {
        dataset = null;
        trainButton.disabled = true;
        predictionDisplay.textContent = "Erro ao carregar a base: " + error.message;
        console.error(error);
    }
}

// mostrar imagem da base
function showDigit() {
    if (!dataset || sampleIndex >= dataset.X_test.length) return;

    const pixels = dataset.X_test[sampleIndex];
    digitDisplay.innerHTML = "";

    const canvas = document.createElement("canvas");
    canvas.width = 160;
    canvas.height = 160;
    const ctx = canvas.getContext("2d");
    const cellSize = 20;

    pixels.forEach((value, index) => {
        const x = (index % 8) * cellSize;
        const y = Math.floor(index / 8) * cellSize;
        const intensity = Math.round(value * 255);
        ctx.fillStyle = `rgb(${intensity}, ${intensity}, ${intensity})`;
        ctx.fillRect(x, y, cellSize, cellSize);
    });

    canvas.style.width = "160px";
    canvas.style.height = "160px";
    canvas.style.imageRendering = "pixelated";
    digitDisplay.appendChild(canvas);

    const caption = document.createElement("p");
    caption.textContent = `Imagem ${sampleIndex + 1} de ${dataset.X_test.length}`;
    digitDisplay.appendChild(caption);
}

// atualizar arquitetura da mlp
function updateArchitecture() {
    const neurons = Number(document.getElementById("neurons").value);
    const activation = document.getElementById("activation").value;

    networkDisplay.innerHTML = `
        <div style="text-align:center; width:100%">
            <div style="display:flex;justify-content:space-around;align-items:center;gap:12px;flex-wrap:wrap">
                <div>
                    <strong style="color:#4263eb;font-size:36px;display:block;line-height:1.2">64</strong>
                    <p style="font-size:13px;margin-top:6px">Entradas</p>
                </div>
                <div>
                    <strong style="color:#8b5cf6;font-size:36px;display:block;line-height:1.2">${neurons}</strong>
                    <p style="font-size:13px;margin-top:6px">Camada oculta</p>
                </div>
                <div>
                    <strong style="color:#10b981;font-size:36px;display:block;line-height:1.2">10</strong>
                    <p style="font-size:13px;margin-top:6px">Saidas</p>
                </div>
            </div>
            <p style="margin-top:20px;font-size:13px;font-weight:600;color:#64748b">
                MLP - ${activation.toUpperCase()}
            </p>
        </div>`;
}

// controles da mlp
document.getElementById("epochs").addEventListener("input", event => {
    document.getElementById("epochs-value").textContent = event.target.value;
});

document.getElementById("neurons").addEventListener("input", event => {
    document.getElementById("neurons-value").textContent = event.target.value;
    updateArchitecture();
});

document.getElementById("activation").addEventListener("change", updateArchitecture);

// desenhar linha
function drawSmoothLine(ctx, points) {
    if (points.length === 0) return;

    ctx.beginPath();
    ctx.moveTo(points[0].x, points[0].y);

    if (points.length === 1) {
        ctx.lineTo(points[0].x, points[0].y);
        ctx.stroke();
        return;
    }

    for (let i = 0; i < points.length - 1; i++) {
        const current = points[i];
        const next = points[i + 1];
        const middleX = (current.x + next.x) / 2;

        ctx.bezierCurveTo(
            middleX, current.y,
            middleX, next.y,
            next.x, next.y
        );
    }

    ctx.stroke();
}

// desenhar pontos
function drawChartPoints(ctx, points, color) {
    points.forEach(point => {
        ctx.beginPath();
        ctx.arc(point.x, point.y, 5, 0, Math.PI * 2);
        ctx.fillStyle = "#ffffff";
        ctx.fill();

        ctx.beginPath();
        ctx.arc(point.x, point.y, 3, 0, Math.PI * 2);
        ctx.fillStyle = color;
        ctx.fill();
    });
}

// desenhar grafico de loss
function drawLossChart() {
    const { ctx, width, height } = createChartCanvas(chartDisplay, 260);
    const left = 55, right = 25, top = 25, bottom = 45;
    const chartWidth = width - left - right;
    const chartHeight = height - top - bottom;

    ctx.clearRect(0, 0, width, height);

    if (trainingLosses.length === 0) {
        ctx.fillStyle = "#94a3b8";
        ctx.font = "14px Arial";
        ctx.textAlign = "center";
        ctx.fillText("O grafico aparecera durante o treinamento", width / 2, height / 2);
        ctx.textAlign = "left";
        return;
    }

    const maxLoss = Math.max(...trainingLosses, 0.1) * 1.15;
    const minLoss = 0;

    ctx.font = "11px Arial";
    ctx.fillStyle = "#94a3b8";
    ctx.strokeStyle = "#edf0f5";
    ctx.lineWidth = 1;

    for (let i = 0; i <= 4; i++) {
        const value = maxLoss - (maxLoss / 4) * i;
        const y = top + (chartHeight / 4) * i;
        ctx.beginPath();
        ctx.moveTo(left, y);
        ctx.lineTo(width - right, y);
        ctx.stroke();
        ctx.textAlign = "right";
        ctx.fillText(value.toFixed(2), left - 10, y + 4);
    }

    const points = trainingLosses.map((value, index) => {
        const x = trainingLosses.length === 1
            ? left + chartWidth / 2
            : left + (index / (trainingLosses.length - 1)) * chartWidth;
        const y = top + chartHeight -
            ((value - minLoss) / (maxLoss - minLoss)) * chartHeight;
        return { x, y };
    });

    if (points.length > 1) {
        const gradient = ctx.createLinearGradient(0, top, 0, height - bottom);
        gradient.addColorStop(0, "rgba(66, 99, 235, 0.25)");
        gradient.addColorStop(1, "rgba(66, 99, 235, 0.01)");
        ctx.beginPath();
        ctx.moveTo(points[0].x, height - bottom);
        points.forEach(point => ctx.lineTo(point.x, point.y));
        ctx.lineTo(points[points.length - 1].x, height - bottom);
        ctx.closePath();
        ctx.fillStyle = gradient;
        ctx.fill();
    }

    const lineGradient = ctx.createLinearGradient(left, 0, width - right, 0);
    lineGradient.addColorStop(0, "#4263eb");
    lineGradient.addColorStop(1, "#8b5cf6");
    ctx.lineWidth = 3;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.strokeStyle = lineGradient;
    drawSmoothLine(ctx, points);
    drawChartPoints(ctx, points, "#4263eb");

    ctx.fillStyle = "#8491a5";
    ctx.font = "11px Arial";
    ctx.textAlign = "center";
    ctx.fillText("Epocas", width / 2, height - 8);
    ctx.textAlign = "left";
    ctx.fillText("LOSS", left, 13);

    const lastValue = trainingLosses[trainingLosses.length - 1];
    ctx.textAlign = "right";
    ctx.fillStyle = "#4263eb";
    ctx.font = "bold 13px Arial";
    ctx.fillText(`Atual: ${lastValue.toFixed(4)}`, width - right, 14);

    ctx.textAlign = "left";
    ctx.fillStyle = "#94a3b8";
    ctx.font = "11px Arial";

    if (trainingLosses.length > 1) {
        ctx.fillText("1", left, height - 23);
        ctx.textAlign = "right";
        ctx.fillText(String(trainingLosses.length), width - right, height - 23);
    } else {
        ctx.textAlign = "center";
        ctx.fillText("1", left + chartWidth / 2, height - 23);
    }
    ctx.textAlign = "left";
}

// atualizar metricas dos testes
function updateTestMetrics() {
    testCountDisplay.textContent = testedCount;
    correctCountDisplay.textContent = correctCount;
    errorCountDisplay.textContent = errorCount;

    const cumulativeAccuracy = testedCount > 0
        ? (correctCount / testedCount) * 100
        : 0;

    cumulativeAccuracyDisplay.textContent = cumulativeAccuracy.toFixed(1) + "%";
    resetTestsButton.disabled = testedCount === 0;

    if (dataset) {
        classifyButton.disabled =
            !model || isTraining || sampleIndex >= dataset.X_test.length;
    }
}

// desenhar grafico da acuracia acumulada
function drawTestChart() {
    const { ctx, width, height } = createChartCanvas(testChartDisplay, 280);
    const left = 55, right = 25, top = 30, bottom = 48;
    const chartWidth = width - left - right;
    const chartHeight = height - top - bottom;

    ctx.clearRect(0, 0, width, height);
    ctx.font = "11px Arial";
    ctx.fillStyle = "#94a3b8";
    ctx.strokeStyle = "#edf0f5";
    ctx.lineWidth = 1;

    [0, 25, 50, 75, 100].forEach(value => {
        const y = top + chartHeight - (value / 100) * chartHeight;
        ctx.beginPath();
        ctx.moveTo(left, y);
        ctx.lineTo(width - right, y);
        ctx.stroke();
        ctx.textAlign = "right";
        ctx.fillText(value + "%", left - 10, y + 4);
    });

    ctx.strokeStyle = "#d8deea";
    ctx.beginPath();
    ctx.moveTo(left, top);
    ctx.lineTo(left, height - bottom);
    ctx.lineTo(width - right, height - bottom);
    ctx.stroke();

    ctx.fillStyle = "#8491a5";
    ctx.font = "11px Arial";
    ctx.textAlign = "left";
    ctx.fillText("ACURACIA", left, 15);
    ctx.textAlign = "center";
    ctx.fillText("Imagens classificadas", left + chartWidth / 2, height - 9);

    if (accuracyHistory.length === 0) {
        ctx.fillStyle = "#94a3b8";
        ctx.font = "14px Arial";
        ctx.fillText(
            "Classifique imagens para acompanhar a evolucao",
            width / 2, height / 2
        );
        ctx.textAlign = "left";
        return;
    }

    const maxTests = Math.max(accuracyHistory.length, 10);
    const points = accuracyHistory.map((value, index) => ({
        x: left + (index / Math.max(maxTests - 1, 1)) * chartWidth,
        y: top + chartHeight - (value / 100) * chartHeight
    }));

    if (points.length > 1) {
        const gradient = ctx.createLinearGradient(0, top, 0, height - bottom);
        gradient.addColorStop(0, "rgba(139, 92, 246, 0.22)");
        gradient.addColorStop(1, "rgba(66, 99, 235, 0.01)");
        ctx.beginPath();
        ctx.moveTo(points[0].x, height - bottom);
        points.forEach(point => ctx.lineTo(point.x, point.y));
        ctx.lineTo(points[points.length - 1].x, height - bottom);
        ctx.closePath();
        ctx.fillStyle = gradient;
        ctx.fill();
    }

    const lineGradient = ctx.createLinearGradient(left, 0, width - right, 0);
    lineGradient.addColorStop(0, "#4263eb");
    lineGradient.addColorStop(1, "#8b5cf6");
    ctx.strokeStyle = lineGradient;
    ctx.lineWidth = 3;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    drawSmoothLine(ctx, points);
    drawChartPoints(ctx, points, "#8b5cf6");

    ctx.fillStyle = "#94a3b8";
    ctx.font = "11px Arial";
    ctx.textAlign = "left";
    ctx.fillText("1", left, height - 25);
    ctx.textAlign = "right";
    ctx.fillText(String(accuracyHistory.length), points[points.length - 1].x, height - 25);

    const currentAccuracy = accuracyHistory[accuracyHistory.length - 1];
    ctx.fillStyle = "#8b5cf6";
    ctx.font = "bold 13px Arial";
    ctx.textAlign = "right";
    ctx.fillText(`Atual: ${currentAccuracy.toFixed(1)}%`, width - right, 15);
    ctx.textAlign = "left";
}

window.addEventListener("resize", () => {
    if (chartDisplay) drawLossChart();
    if (testChartDisplay) drawTestChart();
});

// reiniciar contagem dos testes
function resetTests() {
    if (!model || !dataset || isTraining) return;

    sampleIndex = 0;
    testedCount = 0;
    correctCount = 0;
    errorCount = 0;
    accuracyHistory = [];

    updateTestMetrics();
    drawTestChart();
    showDigit();

    predictionDisplay.textContent =
        "Testes reiniciados. Classifique a primeira imagem para comecar novamente.";
    classifyButton.disabled = false;
}

resetTestsButton.addEventListener("click", resetTests);

// treinar rede neural mlp
async function trainModel() {
    if (!dataset || isTraining) return;

    if (typeof tf === "undefined") {
        predictionDisplay.textContent = "Erro: TensorFlow.js nao foi carregado.";
        return;
    }

    isTraining = true;
    trainButton.disabled = true;
    classifyButton.disabled = true;
    resetTestsButton.disabled = true;
    trainButton.textContent = "Preparando treinamento...";
    accuracyDisplay.textContent = "--";
    lossDisplay.textContent = "--";

    trainingLosses = [];
    sampleIndex = 0;
    testedCount = 0;
    correctCount = 0;
    errorCount = 0;
    accuracyHistory = [];

    updateTestMetrics();
    drawTestChart();
    drawLossChart();

    let xTrain, yTrain, xTest, yTest;
    let evaluation = [];

    try {
        await tf.ready();

        const epochs = Number(document.getElementById("epochs").value);
        const neurons = Number(document.getElementById("neurons").value);
        const learningRate = Number(document.getElementById("learning-rate").value);
        const activation = document.getElementById("activation").value;

        xTrain = tf.tensor2d(dataset.X_train, undefined, "float32");
        yTrain = tf.tensor1d(dataset.y_train, "float32");
        xTest = tf.tensor2d(dataset.X_test, undefined, "float32");
        yTest = tf.tensor1d(dataset.y_test, "float32");

        if (model) model.dispose();
        model = tf.sequential();

        model.add(tf.layers.dense({
            inputShape: [64],
            units: neurons,
            activation: activation
        }));

        model.add(tf.layers.dense({
            units: 10,
            activation: "softmax"
        }));

        model.compile({
            optimizer: tf.train.adam(learningRate),
            loss: "sparseCategoricalCrossentropy",
            metrics: ["accuracy"]
        });

        updateArchitecture();
        predictionDisplay.textContent = "Treinamento iniciado...";
        await tf.nextFrame();

        await model.fit(xTrain, yTrain, {
            epochs: epochs,
            batchSize: 32,
            shuffle: true,
            callbacks: {
                onEpochEnd: async (epoch, logs) => {
                    trainingLosses.push(logs.loss);
                    drawLossChart();
                    trainButton.textContent = `Treinando... ${epoch + 1}/${epochs}`;
                    predictionDisplay.textContent =
                        `Aprendendo... Epoca ${epoch + 1} de ${epochs}`;
                    await tf.nextFrame();
                }
            }
        });

        evaluation = model.evaluate(xTest, yTest);
        const testLoss = (await evaluation[0].data())[0];
        const testAccuracy = (await evaluation[1].data())[0];

        accuracyDisplay.textContent = (testAccuracy * 100).toFixed(2) + "%";
        lossDisplay.textContent = testLoss.toFixed(4);
        predictionDisplay.textContent =
            "Treinamento concluido! Clique em classificar para comecar os testes.";

        showDigit();
        updateTestMetrics();
        drawTestChart();
        classifyButton.disabled = false;
    } catch (error) {
        console.error("Erro no treinamento:", error);
        predictionDisplay.textContent = "Erro no treinamento: " + error.message;
    } finally {
        if (evaluation.length) evaluation.forEach(tensor => tensor.dispose());
        if (xTrain) xTrain.dispose();
        if (yTrain) yTrain.dispose();
        if (xTest) xTest.dispose();
        if (yTest) yTest.dispose();

        isTraining = false;
        trainButton.disabled = !dataset;
        trainButton.textContent = "Treinar rede neural";
        updateTestMetrics();
    }
}

// classificar imagem da base
async function classifyDigit() {
    if (!model || !dataset || isTraining || sampleIndex >= dataset.X_test.length) return;

    classifyButton.disabled = true;
    let input;
    let prediction;

    try {
        showDigit();
        input = tf.tensor2d([dataset.X_test[sampleIndex]]);
        prediction = model.predict(input);

        const probabilities = await prediction.data();
        const predictedDigit = probabilities.indexOf(Math.max(...probabilities));
        const realDigit = dataset.y_test[sampleIndex];
        const wasCorrect = predictedDigit === realDigit;

        testedCount++;
        if (wasCorrect) correctCount++;
        else errorCount++;

        const cumulativeAccuracy = (correctCount / testedCount) * 100;
        accuracyHistory.push(cumulativeAccuracy);
        updateTestMetrics();
        drawTestChart();

        const probabilityBars = Array.from(probabilities)
            .map((probability, digit) => `
                <div class="probability-item">
                    <div class="probability-heading">
                        <span>Digito ${digit}</span>
                        <strong>${(probability * 100).toFixed(1)}%</strong>
                    </div>
                    <div class="probability-track">
                        <div class="probability-fill" style="width:${probability * 100}%"></div>
                    </div>
                </div>
            `).join("");

        predictionDisplay.innerHTML = `
            <div style="width:100%">
                <h2 style="text-align:center;color:#4263eb;margin-bottom:6px">
                    Previsao: ${predictedDigit}
                </h2>
                <p style="text-align:center;margin-bottom:14px">
                    Digito correto: ${realDigit} - ${wasCorrect ? "Acertou!" : "Nao acertou"}
                </p>
                <h4 style="margin-bottom:10px">Probabilidade por classe</h4>
                ${probabilityBars}
            </div>`;

        sampleIndex++;

        if (sampleIndex < dataset.X_test.length) {
            showDigit();
        } else {
            digitDisplay.innerHTML = `
                <p style="text-align:center;padding:25px">
                    Todas as imagens da base de teste foram classificadas.
                </p>`;
            predictionDisplay.innerHTML += `
                <p style="text-align:center;margin-top:18px;font-weight:600;color:#4263eb">
                    Teste concluido! Voce classificou todas as imagens.
                </p>`;
        }
    } catch (error) {
        console.error("Erro na classificacao:", error);
        predictionDisplay.textContent = "Erro na classificacao: " + error.message;
    } finally {
        if (input) input.dispose();
        if (prediction) prediction.dispose();
        updateTestMetrics();
    }
}

// disponibilizar funcoes para os botoes
window.trainModel = trainModel;
window.classifyDigit = classifyDigit;

// desafio nao supervisionado - som
const somElements = {
    grid: document.getElementById("som-grid-size"),
    learningRate: document.getElementById("som-learning-rate"),
    iterations: document.getElementById("som-iterations"),
    radius: document.getElementById("som-radius"),
    trainButton: document.getElementById("som-train-btn"),
    resetButton: document.getElementById("som-reset-btn"),
    status: document.getElementById("som-status"),
    progress: document.getElementById("som-progress-bar"),
    architecture: document.getElementById("som-architecture"),
    activationMap: document.getElementById("som-activation-map"),
    uMatrix: document.getElementById("som-umatrix"),
    quantization: document.getElementById("som-quantization"),
    topographic: document.getElementById("som-topographic"),
    activeNeurons: document.getElementById("som-active-neurons"),
    trainingTime: document.getElementById("som-training-time"),
    details: document.getElementById("som-cluster-details"),
    nutrientProfile: document.getElementById("som-nutrient-profile"),
    neighbors: document.getElementById("som-neighbor-analysis"),
    componentSelect: document.getElementById("som-component-select"),
    componentMap: document.getElementById("som-component-map"),
    history: document.getElementById("som-experiment-history"),
    compareButton: document.getElementById("som-compare-btn"),
    comparison: document.getElementById("som-comparison")
};

// identificar os principais nutrientes para a visualizacao inicial e p personalizar
function getPrincipalNutrientIndexes() {
    if (!somData || !somData.featureNames) return [];

    const keywords =
        /energia|caloria|proteina|carboidrato|lipidio|gordura|fibra|sodio/i;

    const indexes = somData.featureNames
        .map((name, index) => {
            const label = getFeatureLabel(name)
                .normalize("NFD")
                .replace(/[\u0300-\u036f]/g, "");

            return { index, label };
        })
        .filter(item => keywords.test(item.label))
        .map(item => item.index);

    return indexes.length
        ? indexes
        : somData.featureNames.map((_, index) => index).slice(0, 5);
}

// filtro de nutrientes
somElements.nutrientProfile.addEventListener("change", event => {
    if (event.target.id === "som-nutrient-filter") {
        somNutrientFilter = event.target.value;

        if (somNutrientFilter === "personalizar" &&
            somSelectedNutrients.length === 0) {
            somSelectedNutrients = getPrincipalNutrientIndexes();
        }

        if (selectedSomCell !== null) {
            renderSomNutrientProfile(selectedSomCell);
        }
    }

    if (event.target.classList.contains("som-nutrient-checkbox")) {
        const index = Number(event.target.value);

        if (event.target.checked) {
            if (!somSelectedNutrients.includes(index)) {
                somSelectedNutrients.push(index);
            }
        } else {
            somSelectedNutrients = somSelectedNutrients.filter(
                item => item !== index
            );
        }

        if (selectedSomCell !== null) {
            renderSomNutrientProfile(selectedSomCell);
        }
    }
});

function parseCSVLine(line) {
    const result = [];
    let value = "";
    let insideQuotes = false;

    for (let i = 0; i < line.length; i++) {
        const char = line[i];

        if (char === '"') {
            if (insideQuotes && line[i + 1] === '"') {
                value += '"';
                i++;
            } else {
                insideQuotes = !insideQuotes;
            }
        } else if (char === "," && !insideQuotes) {
            result.push(value.trim());
            value = "";
        } else {
            value += char;
        }
    }

    result.push(value.trim());
    return result;
}

function parseNumber(value) {
    if (value === null || value === undefined || value === "") return NaN;
    const normalized = String(value).trim().replace(",", ".");
    return Number(normalized);
}

async function loadSomData() {
    try {
        somElements.status.textContent = "Carregando base nutricional...";
        const response = await fetch("./data/tbca_som.csv");

        if (!response.ok) {
            throw new Error("Nao foi possivel carregar data/tbca_som.csv.");
        }

        const csvText = await response.text();
        const lines = csvText.replace(/^\uFEFF/, "").split(/\r?\n/).filter(line => line.trim());

        if (lines.length < 2) throw new Error("A base CSV esta vazia.");

        const headers = parseCSVLine(lines[0]);
        const featureIndexes = headers
            .map((header, index) => ({ header: header.trim(), index }))
            .filter(item => item.header.toLowerCase().startsWith("n_"));

        if (featureIndexes.length === 0) {
            throw new Error("Nao encontrei colunas nutricionais com prefixo n_.");
        }

        const groupIndex = headers.findIndex(header => header.toLowerCase() === "grupo");
        const descriptionIndex = headers.findIndex(header =>
            ["descricao", "descriÃ§Ã£o", "alimento", "nome"].includes(header.toLowerCase())
        );

        const rows = [];

        for (let i = 1; i < lines.length; i++) {
            const values = parseCSVLine(lines[i]);
            const features = featureIndexes.map(item => parseNumber(values[item.index]));

            if (features.every(Number.isFinite)) {
                rows.push({
                    features,
                    group: groupIndex >= 0 ? (values[groupIndex] || "Sem grupo") : "Sem grupo",
                    description: descriptionIndex >= 0
                        ? (values[descriptionIndex] || `Alimento ${i}`)
                        : `Alimento ${i}`
                });
            }
        }

        if (rows.length < 2) throw new Error("Nao ha linhas numericas suficientes para treinar.");

        somData = {
            rows,
            featureNames: featureIndexes.map(item => item.header),
            groups: [...new Set(rows.map(row => row.group))]
        };

        somElements.status.textContent =
            `Base carregada: ${rows.length} alimentos e ${featureIndexes.length} variaveis nutricionais.`;
        somElements.trainButton.disabled = false;
    } catch (error) {
        console.error("Erro ao carregar a base SOM:", error);
        somElements.status.textContent = "Erro ao carregar a base: " + error.message;
        somElements.trainButton.disabled = true;
    }
}

function distanceSquared(a, b) {
    let total = 0;
    for (let i = 0; i < a.length; i++) {
        const difference = a[i] - b[i];
        total += difference * difference;
    }
    return total;
}

function findBestMatchingUnit(weights, vector, size) {
    let bestIndex = 0;
    let bestDistance = Infinity;

    for (let i = 0; i < weights.length; i++) {
        const distance = distanceSquared(weights[i], vector);
        if (distance < bestDistance) {
            bestDistance = distance;
            bestIndex = i;
        }
    }

    return {
        index: bestIndex,
        row: Math.floor(bestIndex / size),
        col: bestIndex % size,
        distance: Math.sqrt(bestDistance)
    };
}

function createSomModel(size, featureCount, initialRows) {
    const weights = [];

    for (let i = 0; i < size * size; i++) {
        const source = initialRows[Math.floor(Math.random() * initialRows.length)].features;
        weights.push(source.slice());
    }

    return {
        size,
        featureCount,
        weights,
        hits: new Array(size * size).fill(0),
        assignments: new Array(size * size).fill(null),
        quantizationError: null,
        topographicError: null,
        activeCount: 0,
        elapsed: 0
    };
}

function getTwoBestUnits(weights, vector, size) {
    let first = { index: -1, distance: Infinity };
    let second = { index: -1, distance: Infinity };

    weights.forEach((weight, index) => {
        const distance = distanceSquared(weight, vector);
        if (distance < first.distance) {
            second = first;
            first = { index, distance };
        } else if (distance < second.distance) {
            second = { index, distance };
        }
    });

    return {
        first: {
            ...first,
            row: Math.floor(first.index / size),
            col: first.index % size
        },
        second: {
            ...second,
            row: Math.floor(second.index / size),
            col: second.index % size
        }
    };
}

function updateSomMetrics(targetModel, rows) {
    const hits = new Array(targetModel.weights.length).fill(0);
    const assignments = Array.from(
        { length: targetModel.weights.length },
        () => []
    );

    let totalDistance = 0;
    let topographicFailures = 0;

    rows.forEach(row => {
        const best = getTwoBestUnits(targetModel.weights, row.features, targetModel.size);
        hits[best.first.index]++;
        assignments[best.first.index].push(row);
        totalDistance += Math.sqrt(best.first.distance);

        const rowDistance = Math.abs(best.first.row - best.second.row);
        const colDistance = Math.abs(best.first.col - best.second.col);

        if (rowDistance + colDistance > 1) topographicFailures++;
    });

    targetModel.hits = hits;
    targetModel.assignments = assignments;
    targetModel.quantizationError = totalDistance / rows.length;
    targetModel.topographicError = topographicFailures / rows.length;
    targetModel.activeCount = hits.filter(value => value > 0).length;
}

function sleepForBrowser() {
    return new Promise(resolve => setTimeout(resolve, 0));
}

async function trainSomModel(size, learningRate, iterations, initialRadius, rows, onProgress) {
    const started = performance.now();
    const targetModel = createSomModel(size, rows[0].features.length, rows);
    const weights = targetModel.weights;
    const total = Math.max(1, iterations);

    for (let iteration = 0; iteration < total; iteration++) {
        const sample = rows[Math.floor(Math.random() * rows.length)].features;
        const winner = findBestMatchingUnit(weights, sample, size);

        const progress = iteration / total;
        const currentRate = learningRate * (1 - progress);
        const radius = Math.max(0.5, initialRadius * (1 - progress));
        const radiusSquared = radius * radius;

        for (let index = 0; index < weights.length; index++) {
            const row = Math.floor(index / size);
            const col = index % size;
            const rowDistance = row - winner.row;
            const colDistance = col - winner.col;
            const gridDistance = rowDistance * rowDistance + colDistance * colDistance;

            if (gridDistance > radiusSquared * 9) continue;

            const influence = Math.exp(-gridDistance / (2 * radiusSquared));
            const adjustment = currentRate * influence;
            const weight = weights[index];

            for (let feature = 0; feature < weight.length; feature++) {
                weight[feature] += adjustment * (sample[feature] - weight[feature]);
            }
        }

        if (iteration % 200 === 0 || iteration === total - 1) {
            if (onProgress) onProgress((iteration + 1) / total);
            if (iteration % 400 === 0) await sleepForBrowser();
        }
    }

    updateSomMetrics(targetModel, rows);
    targetModel.elapsed = performance.now() - started;
    return targetModel;
}

function getGroupColor(group, groups) {
    const palette = [
        "#4263eb", "#8b5cf6", "#10b981", "#f59e0b", "#ef6464",
        "#06b6d4", "#d946ef", "#84cc16", "#f97316", "#64748b",
        "#0f766e", "#7c3aed", "#be123c", "#0369a1", "#a16207"
    ];
    const index = Math.max(0, groups.indexOf(group));
    return palette[index % palette.length];
}

function dominantGroup(items) {
    if (!items || items.length === 0) return null;
    const counts = new Map();
    items.forEach(item => counts.set(item.group, (counts.get(item.group) || 0) + 1));
    return [...counts.entries()].sort((a, b) => b[1] - a[1])[0][0];
}

function renderSomArchitecture(targetModel) {
    const size = targetModel.size;
    const count = size * size;

    somElements.architecture.innerHTML = `
        <div style="width:100%">
            <div style="display:flex;justify-content:center;align-items:center;gap:24px;flex-wrap:wrap">
                <div>
                    <strong style="display:block;color:#8b5cf6;font-size:30px">${size} x ${size}</strong>
                    <span style="color:#64748b;font-size:11px">Grade de neuronios</span>
                </div>
                <div>
                    <strong style="display:block;color:#4263eb;font-size:30px">${count}</strong>
                    <span style="color:#64748b;font-size:11px">Neuronios no mapa</span>
                </div>
                <div>
                    <strong style="display:block;color:#10b981;font-size:30px">${targetModel.featureCount}</strong>
                    <span style="color:#64748b;font-size:11px">Variaveis de entrada</span>
                </div>
            </div>
            <p style="margin-top:16px;color:#64748b;font-size:11px">
                Cada neuronio possui um vetor de pesos com ${targetModel.featureCount} dimensoes.
            </p>
        </div>`;
}

function renderSomActivationMap(targetModel) {
    const size = targetModel.size;
    const cellSize = Math.max(14, Math.min(34, Math.floor(310 / size)));
    const canvas = document.createElement("canvas");
    canvas.width = size * cellSize;
    canvas.height = size * cellSize;
    canvas.style.width = "100%";
    canvas.style.maxWidth = `${size * cellSize}px`;
    canvas.style.height = "auto";

    const ctx = canvas.getContext("2d");
    const maxHits = Math.max(...targetModel.hits, 1);

    targetModel.hits.forEach((hits, index) => {
        const row = Math.floor(index / size);
        const col = index % size;
        const group = dominantGroup(targetModel.assignments[index]);
        const baseColor = group ? getGroupColor(group, somData.groups) : "#e5e7eb";
        const intensity = hits === 0 ? 0.18 : 0.35 + (hits / maxHits) * 0.65;

        ctx.globalAlpha = intensity;
        ctx.fillStyle = baseColor;
        ctx.fillRect(col * cellSize, row * cellSize, cellSize, cellSize);
        ctx.globalAlpha = 1;
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1;
        ctx.strokeRect(col * cellSize, row * cellSize, cellSize, cellSize);
    });

    somElements.activationMap.innerHTML = "";
    somElements.activationMap.appendChild(canvas);

    const legend = document.createElement("div");
    legend.style.cssText = "display:flex;flex-wrap:wrap;gap:8px;margin-top:10px;justify-content:center;width:100%";

    somData.groups.slice(0, 12).forEach(group => {
        const item = document.createElement("span");
        item.style.cssText = "display:inline-flex;align-items:center;gap:4px;font-size:10px;color:#64748b";
        const swatch = document.createElement("span");
        swatch.style.cssText = `width:9px;height:9px;border-radius:3px;background:${getGroupColor(group, somData.groups)}`;
        item.appendChild(swatch);
        item.appendChild(document.createTextNode(group));
        legend.appendChild(item);
    });

    somElements.activationMap.appendChild(legend);
}

function renderSomUMatrix(targetModel) {
    const size = targetModel.size;
    const distances = new Array(size * size).fill(0);
    let maximum = 0;

    for (let row = 0; row < size; row++) {
        for (let col = 0; col < size; col++) {
            const index = row * size + col;
            const neighbors = [];

            if (row > 0) neighbors.push((row - 1) * size + col);
            if (row < size - 1) neighbors.push((row + 1) * size + col);
            if (col > 0) neighbors.push(row * size + col - 1);
            if (col < size - 1) neighbors.push(row * size + col + 1);

            const average = neighbors.reduce((sum, neighbor) =>
                sum + Math.sqrt(distanceSquared(
                    targetModel.weights[index],
                    targetModel.weights[neighbor]
                )), 0) / Math.max(neighbors.length, 1);

            distances[index] = average;
            maximum = Math.max(maximum, average);
        }
    }

    const cellSize = Math.max(14, Math.min(34, Math.floor(310 / size)));
    const canvas = document.createElement("canvas");
    canvas.width = size * cellSize;
    canvas.height = size * cellSize;
    canvas.style.width = "100%";
    canvas.style.maxWidth = `${size * cellSize}px`;
    canvas.style.height = "auto";

    const ctx = canvas.getContext("2d");

    distances.forEach((distance, index) => {
        const value = maximum > 0 ? distance / maximum : 0;
        const shade = Math.round(245 - value * 190);
        const row = Math.floor(index / size);
        const col = index % size;
        ctx.fillStyle = `rgb(${shade}, ${shade}, ${shade})`;
        ctx.fillRect(col * cellSize, row * cellSize, cellSize, cellSize);
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1;
        ctx.strokeRect(col * cellSize, row * cellSize, cellSize, cellSize);
    });

    somElements.uMatrix.innerHTML = "";
    somElements.uMatrix.appendChild(canvas);
}

function renderSomMetrics(targetModel) {
    somElements.quantization.textContent = targetModel.quantizationError.toFixed(4);
    somElements.topographic.textContent =
        (targetModel.topographicError * 100).toFixed(2) + "%";
    somElements.activeNeurons.textContent =
        `${targetModel.activeCount} / ${targetModel.size * targetModel.size}`;
    somElements.trainingTime.textContent =
        (targetModel.elapsed / 1000).toFixed(2) + " s";
}

// mostrar detalhes da gaveta selecionada
function showSomCell(index) {
    if (!somModel || index < 0 || index >= somModel.assignments.length) return;

    selectedSomCell = index;

    const size = somModel.size;
    const row = Math.floor(index / size);
    const col = index % size;
    const items = somModel.assignments[index] || [];

    const groupCounts = new Map();

    items.forEach(item => {
        groupCounts.set(item.group, (groupCounts.get(item.group) || 0) + 1);
    });

    const groups = [...groupCounts.entries()]
        .sort((a, b) => b[1] - a[1]);

    const groupHTML = groups.length
        ? groups.slice(0, 6).map(([group, count]) => `
            <span style="
                padding:5px 8px;
                background:#f1edff;
                border-radius:6px;
                color:#6846b8;
                font-size:10px">
                ${escapeHTML(group)} - ${count}
            </span>
        `).join("")
        : "<span style='color:#94a3b8;font-size:11px'>Nenhum grupo associado.</span>";

    const foodHTML = items.length
        ? items.slice(0, 12).map(item => `
            <li>
                ${escapeHTML(item.description)}
                <span style="color:#94a3b8">
                    (${escapeHTML(item.group)})
                </span>
            </li>
        `).join("")
        : "<li>Nenhum alimento associado a esta gaveta.</li>";

    somElements.details.innerHTML = `
        <div style="display:flex;justify-content:space-between;gap:10px;flex-wrap:wrap">
            <strong style="color:#334155">
                Gaveta ${row + 1}, ${col + 1}
            </strong>
            <span style="color:#8b5cf6;font-weight:700">
                ${items.length} alimento(s)
            </span>
        </div>

        <p style="margin:10px 0;color:#64748b">
            Distribuicao dos grupos encontrados nesta gaveta
        </p>

        <div style="display:flex;gap:7px;flex-wrap:wrap;margin-bottom:14px">
            ${groupHTML}
        </div>

        <strong style="color:#334155">Alimentos associados</strong>

        <ul class="som-food-list">
            ${foodHTML}
        </ul>

        ${items.length > 12 ? `
            <p style="margin-top:8px;color:#94a3b8">
                Exibindo 12 de ${items.length} alimentos.
            </p>
        ` : ""}
    `;

    renderSomNutrientProfile(index);
    renderSomNeighbors(index);
}

function getFeatureLabel(featureName) {
    return featureName
        .replace(/^n_/, "")
        .replace(/_/g, " ")
        .replace(/\b\w/g, letter => letter.toUpperCase());
}

function renderSomNutrientProfile(index) {
    if (!somModel || !somData || !somElements.nutrientProfile) return;

    const items = somModel.assignments[index] || [];

    if (items.length === 0) {
        somElements.nutrientProfile.innerHTML = `
            <p>Esta gaveta nao possui alimentos associados para calcular medias.</p>
            <label for="som-nutrient-filter"
                style="display:block;font-size:12px;font-weight:600;margin:12px 0 7px">
                Nutrientes exibidos
            </label>
            <select id="som-nutrient-filter"
                style="width:100%;padding:9px;border:1px solid #dbe1ea;border-radius:8px;background:white">
                <option value="principais" ${somNutrientFilter === "principais" ? "selected" : ""}>Principais</option>
                <option value="todos" ${somNutrientFilter === "todos" ? "selected" : ""}>Todos</option>
                <option value="personalizar" ${somNutrientFilter === "personalizar" ? "selected" : ""}>Personalizar</option>
            </select>`;
        return;
    }

    const averages = somData.featureNames.map((name, featureIndex) => {
        const average = items.reduce(
            (sum, item) => sum + item.features[featureIndex], 0
        ) / items.length;

        return {
            index: featureIndex,
            label: getFeatureLabel(name),
            value: average
        };
    });

    const principalIndexes = getPrincipalNutrientIndexes();

    let visibleItems = averages;

    if (somNutrientFilter === "principais") {
        visibleItems = averages.filter(item =>
            principalIndexes.includes(item.index)
        );
    }

    if (somNutrientFilter === "personalizar") {
        visibleItems = averages.filter(item =>
            somSelectedNutrients.includes(item.index)
        );
    }

    const maxValue = Math.max(
        ...visibleItems.map(item => Math.abs(item.value)),
        0.000001
    );

    const checkboxes = somNutrientFilter === "personalizar"
        ? `
            <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:7px;margin:12px 0">
                ${averages.map(item => `
                    <label style="display:flex;align-items:center;gap:6px;font-size:11px;color:#64748b">
                        <input
                            type="checkbox"
                            class="som-nutrient-checkbox"
                            value="${item.index}"
                            ${somSelectedNutrients.includes(item.index) ? "checked" : ""}
                        >
                        ${escapeHTML(item.label)}
                    </label>
                `).join("")}
            </div>
        `
        : "";

    const bars = visibleItems.length
        ? visibleItems.map(item => {
            const width = Math.min(
                100,
                Math.abs(item.value) / maxValue * 100
            );

            return `
                <div class="som-nutrient-item">
                    <span class="som-nutrient-name">
                        ${escapeHTML(item.label)}
                    </span>

                    <div class="som-nutrient-track">
                        <div
                            class="som-nutrient-fill"
                            style="width:${width}%">
                        </div>
                    </div>

                    <span class="som-nutrient-value">
                        ${item.value.toFixed(3)}
                    </span>
                </div>
            `;
        }).join("")
        : "<p style='color:#94a3b8;font-size:12px'>Selecione pelo menos um nutriente.</p>";

    somElements.nutrientProfile.innerHTML = `
        <div style="margin-bottom:14px">
            <label for="som-nutrient-filter"
                style="display:block;font-size:12px;font-weight:600;margin-bottom:7px">
                Nutrientes exibidos
            </label>

            <select id="som-nutrient-filter"
                style="width:100%;padding:9px;border:1px solid #dbe1ea;border-radius:8px;background:white">
                <option value="principais" ${somNutrientFilter === "principais" ? "selected" : ""}>
                    Principais
                </option>
                <option value="todos" ${somNutrientFilter === "todos" ? "selected" : ""}>
                    Todos
                </option>
                <option value="personalizar" ${somNutrientFilter === "personalizar" ? "selected" : ""}>
                    Personalizar
                </option>
            </select>

            ${checkboxes}
        </div>

        <div>
            ${bars}
        </div>
    `;
}

function renderSomNeighbors(index) {
    if (!somModel) return;

    const size = somModel.size;
    const row = Math.floor(index / size);
    const col = index % size;

    const positions = [
        { name: "Acima", row: row - 1, col },
        { name: "Abaixo", row: row + 1, col },
        { name: "Esquerda", row, col: col - 1 },
        { name: "Direita", row, col: col + 1 }
    ];

    const validNeighbors = positions.filter(position =>
        position.row >= 0 &&
        position.row < size &&
        position.col >= 0 &&
        position.col < size
    );

    somElements.neighbors.innerHTML = validNeighbors.map(position => {
        const neighborIndex = position.row * size + position.col;
        const neighborItems = somModel.assignments[neighborIndex] || [];

        const distance = Math.sqrt(
            distanceSquared(
                somModel.weights[index],
                somModel.weights[neighborIndex]
            )
        );

        return `
            <div class="som-neighbor-item">
                <strong>${position.name}</strong>
                <span>Gaveta ${position.row + 1}, ${position.col + 1}</span>
                <span>${neighborItems.length} alimento(s)</span>
                <span>Distancia: ${distance.toFixed(3)}</span>
            </div>
        `;
    }).join("");
}

function setupSomComponentSelector() {
    if (!somData || !somElements.componentSelect) return;

    somElements.componentSelect.innerHTML = somData.featureNames
        .map((name, index) => `
            <option value="${index}">
                ${escapeHTML(getFeatureLabel(name))}
            </option>
        `).join("");

    somElements.componentSelect.disabled = false;
    renderSomComponentPlane();
}

function renderSomComponentPlane() {
    if (!somModel || !somData) return;

    const featureIndex = Number(somElements.componentSelect.value);

    if (!Number.isInteger(featureIndex) ||
        featureIndex < 0 ||
        featureIndex >= somModel.featureCount) {
        return;
    }

    const size = somModel.size;
    const cellSize = Math.max(14, Math.min(34, Math.floor(310 / size)));

    const canvas = document.createElement("canvas");
    canvas.width = size * cellSize;
    canvas.height = size * cellSize;
    canvas.style.width = "100%";
    canvas.style.maxWidth = `${size * cellSize}px`;
    canvas.style.height = "auto";

    const ctx = canvas.getContext("2d");

    const values = somModel.weights.map(weight => weight[featureIndex]);
    const minimum = Math.min(...values);
    const maximum = Math.max(...values);
    const range = maximum - minimum || 1;

    values.forEach((value, index) => {
        const normalized = (value - minimum) / range;

        const red = Math.round(66 + normalized * 110);
        const green = Math.round(99 + normalized * 40);
        const blue = Math.round(235 - normalized * 90);

        const row = Math.floor(index / size);
        const col = index % size;

        ctx.fillStyle = `rgb(${red}, ${green}, ${blue})`;
        ctx.fillRect(
            col * cellSize,
            row * cellSize,
            cellSize,
            cellSize
        );

        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1;
        ctx.strokeRect(
            col * cellSize,
            row * cellSize,
            cellSize,
            cellSize
        );

        if (selectedSomCell === index) {
            ctx.strokeStyle = "#111827";
            ctx.lineWidth = 3;
            ctx.strokeRect(
                col * cellSize + 1.5,
                row * cellSize + 1.5,
                cellSize - 3,
                cellSize - 3
            );
        }
    });

    somElements.componentMap.innerHTML = "";
    somElements.componentMap.appendChild(canvas);

    const legend = document.createElement("div");
    legend.style.cssText = `
        display:flex;
        justify-content:space-between;
        width:100%;
        max-width:${size * cellSize}px;
        margin-top:10px;
        color:#64748b;
        font-size:10px;
    `;

    legend.innerHTML = `
        <span>Menor valor: ${minimum.toFixed(3)}</span>
        <strong>${escapeHTML(getFeatureLabel(somData.featureNames[featureIndex]))}</strong>
        <span>Maior valor: ${maximum.toFixed(3)}</span>
    `;

    somElements.componentMap.appendChild(legend);
}

function saveSomExperiment() {
    if (!somModel) return;

    const experiment = {
        id: Date.now() + Math.random(),
        date: new Date().toLocaleTimeString("pt-BR"),
        size: somModel.size,
        learningRate: Number(somElements.learningRate.value),
        iterations: Number(somElements.iterations.value),
        radius: Number(somElements.radius.value),
        quantizationError: somModel.quantizationError,
        topographicError: somModel.topographicError,
        activeCount: somModel.activeCount,
        elapsed: somModel.elapsed,
        weights: somModel.weights.map(weight => weight.slice()),
        hits: somModel.hits.slice(),
        assignments: somModel.assignments.map(items => items.slice()),
        featureCount: somModel.featureCount
    };

    somExperiments.push(experiment);
    renderSomExperimentHistory();
}

function renderSomExperimentHistory() {
    if (!somElements.history) return;

    if (somExperiments.length === 0) {
        somElements.history.textContent =
            "Seus treinamentos aparecerao aqui depois de realizados.";
        return;
    }

    somElements.history.innerHTML = somExperiments
        .map((experiment, index) => `
            <div class="som-experiment-item">
                <strong>
                    Experimento ${index + 1} - ${experiment.size} - ${experiment.size}
                </strong>

                <p>
                    Realizado as ${experiment.date}
                    - Taxa ${experiment.learningRate}
                    - ${experiment.iterations.toLocaleString("pt-BR")} iteracoes
                    - Raio ${experiment.radius}
                </p>

                <p>
                    QE ${experiment.quantizationError.toFixed(4)}
                    - TE ${(experiment.topographicError * 100).toFixed(2)}%
                    - ${experiment.activeCount} neuronios ativos
                </p>

                <button
                    type="button"
                    data-experiment-index="${index}">
                    Visualizar este mapa
                </button>
            </div>
        `).join("");
}

function loadSomExperiment(index) {
    const experiment = somExperiments[index];
    if (!experiment) return;

    somModel = {
        size: experiment.size,
        featureCount: experiment.featureCount,
        weights: experiment.weights.map(weight => weight.slice()),
        hits: experiment.hits.slice(),
        assignments: experiment.assignments.map(items => items.slice()),
        quantizationError: experiment.quantizationError,
        topographicError: experiment.topographicError,
        activeCount: experiment.activeCount,
        elapsed: experiment.elapsed
    };

    selectedSomCell = null;
    selectedSomExperiment = index;

    somElements.grid.value = String(experiment.size);
    somElements.learningRate.value = String(experiment.learningRate);
    somElements.iterations.value = String(experiment.iterations);
    somElements.radius.value = String(experiment.radius);

    renderSom();

    somElements.status.textContent =
        `Visualizando o experimento ${index + 1} do historico.`;

    somElements.details.textContent =
        "Selecione uma gaveta do mapa para explorar seus alimentos.";
}

function escapeHTML(value) {
    return String(value).replace(/[&<>"']/g, char => ({
        "&": "&amp;",
        "<": "&lt;",
        ">": "&gt;",
        '"': "&quot;",
        "'": "&#39;"
    })[char]);
}

function renderSom() {
    if (!somModel) return;

    renderSomArchitecture(somModel);
    renderSomActivationMap(somModel);
    renderSomUMatrix(somModel);
    renderSomMetrics(somModel);

    somElements.resetButton.disabled = false;
    somElements.compareButton.disabled = false;

    setupSomComponentSelector();

    somElements.details.textContent =
        "Selecione uma gaveta do mapa de ativacao para explorar os alimentos.";

    somElements.nutrientProfile.textContent =
        "Selecione uma gaveta para visualizar as medias nutricionais.";

    somElements.neighbors.textContent =
        "Selecione uma gaveta para analisar seus vizinhos.";
}

async function trainSom() {
    if (!somData || somTraining) return;

    somTraining = true;
    somElements.trainButton.disabled = true;
    somElements.resetButton.disabled = true;
    somElements.compareButton.disabled = true;
    somElements.status.textContent = "Treinamento em andamento...";
    somElements.progress.style.width = "0%";

    const size = Number(somElements.grid.value);
    const rate = Number(somElements.learningRate.value);
    const iterations = Number(somElements.iterations.value);
    const radius = Number(somElements.radius.value);

    try {
        somTrainingStart = performance.now();

        somModel = await trainSomModel(
            size,
            rate,
            iterations,
            radius,
            somData.rows,
            progress => {
                somElements.progress.style.width =
                    (progress * 100).toFixed(1) + "%";

                somElements.status.textContent =
                    `Treinando mapa... ${(progress * 100).toFixed(0)}%`;
            }
        );

        selectedSomCell = null;
        selectedSomExperiment = null;

        renderSom();
        saveSomExperiment();

        somElements.status.textContent =
            "Treinamento concluido. Explore as regioes do mapa.";

        somElements.progress.style.width = "100%";

    } catch (error) {
        console.error("Erro no treinamento SOM:", error);
        somElements.status.textContent =
            "Erro no treinamento: " + error.message;

    } finally {
        somTraining = false;
        somElements.trainButton.disabled = false;
        somElements.resetButton.disabled = !somModel;
        somElements.compareButton.disabled = !somModel;
    }
}

function resetSom() {
    if (somTraining) return;

    somModel = null;
    selectedSomCell = null;
    selectedSomExperiment = null;

    somElements.progress.style.width = "0%";
    somElements.status.textContent =
        "Experimento reiniciado. Configure os parametros e treine novamente.";

    somElements.architecture.textContent =
        "Configure e treine a rede para visualizar sua arquitetura.";

    somElements.activationMap.textContent =
        "O mapa de ativacao aparecera aqui.";

    somElements.uMatrix.textContent =
        "A U-Matrix aparecera aqui.";

    somElements.quantization.textContent = "--";
    somElements.topographic.textContent = "--";
    somElements.activeNeurons.textContent = "--";
    somElements.trainingTime.textContent = "--";

    somElements.details.textContent =
        "Treine o mapa e selecione uma regiao para explorar os agrupamentos.";

    somElements.nutrientProfile.textContent =
        "Selecione uma gaveta para visualizar as medias nutricionais.";

    somElements.neighbors.textContent =
        "Selecione uma gaveta para analisar seus vizinhos.";

    somElements.componentSelect.innerHTML =
        "<option value=''>Treine a SOM primeiro</option>";

    somElements.componentSelect.disabled = true;

    somElements.componentMap.textContent =
        "O mapa por caracteristica aparecera aqui.";

    somElements.resetButton.disabled = true;
    somElements.compareButton.disabled = true;
}

async function compareSomArchitectures() {
    if (!somData || somTraining) return;

    somTraining = true;
    somElements.trainButton.disabled = true;
    somElements.compareButton.disabled = true;
    somElements.resetButton.disabled = true;
    somElements.comparison.textContent = "Comparando arquiteturas...";

    const originalModel = somModel;
    const originalSelection = selectedSomCell;
    const rate = Number(somElements.learningRate.value);
    const iterations = Math.min(Number(somElements.iterations.value), 3000);
    const radius = Number(somElements.radius.value);
    const sizes = [5, 10, 15];
    const results = [];

    try {
        for (const size of sizes) {
            somElements.comparison.textContent =
                `Treinando e avaliando mapa ${size} x ${size}...`;

            const result = await trainSomModel(
                size, rate, iterations, radius, somData.rows,
                progress => {
                    somElements.comparison.dataset.progress =
                        (progress * 100).toFixed(0);
                }
            );

            results.push({
                size,
                qe: result.quantizationError,
                te: result.topographicError,
                active: result.activeCount,
                total: size * size,
                elapsed: result.elapsed
            });

            await sleepForBrowser();
        }

        somElements.comparison.innerHTML = `
            <h4 style="color:#334155;margin-bottom:12px">Resultados da comparacao</h4>
            <div style="overflow-x:auto">
                <table style="width:100%;border-collapse:collapse;text-align:left;font-size:11px">
                    <thead>
                        <tr style="color:#64748b;border-bottom:1px solid #e2e8f0">
                            <th style="padding:9px">Mapa</th>
                            <th style="padding:9px">Erro de quantizacao</th>
                            <th style="padding:9px">Erro topografico</th>
                            <th style="padding:9px">Neuronios ativos</th>
                            <th style="padding:9px">Tempo</th>
                        </tr>
                    </thead>
                    <tbody>
                        ${results.map(result => `
                            <tr style="border-bottom:1px solid #edf0f5">
                                <td style="padding:9px;font-weight:700">${result.size} x ${result.size}</td>
                                <td style="padding:9px">${result.qe.toFixed(4)}</td>
                                <td style="padding:9px">${(result.te * 100).toFixed(2)}%</td>
                                <td style="padding:9px">${result.active} / ${result.total}</td>
                                <td style="padding:9px">${(result.elapsed / 1000).toFixed(2)} s</td>
                            </tr>
                        `).join("")}
                    </tbody>
                </table>
            </div>
            <p style="margin-top:12px;color:#64748b">
                A comparacao usa a mesma base e os mesmos parametros de aprendizado.
                O treinamento de cada tamanho e executado novamente, portanto os resultados podem variar um pouco.
            </p>`;

    } catch (error) {
        console.error("Erro na comparacao:", error);
        somElements.comparison.textContent = "Erro na comparacao: " + error.message;
    } finally {
        somModel = originalModel;
        selectedSomCell = originalSelection;
        somTraining = false;
        somElements.trainButton.disabled = false;
        somElements.resetButton.disabled = !somModel;
        somElements.compareButton.disabled = !somModel;

        if (somModel) {
            renderSom();
            if (selectedSomCell !== null) showSomCell(selectedSomCell);
        }
    }
}

// ligar os botoes e interacoes da som
somElements.trainButton.addEventListener("click", trainSom);
somElements.resetButton.addEventListener("click", resetSom);
somElements.compareButton.addEventListener("click", compareSomArchitectures);
somElements.componentSelect.addEventListener("change", () => {
    renderSomComponentPlane();
});

somElements.history.addEventListener("click", event => {
    const button = event.target.closest("[data-experiment-index]");
    if (!button) return;

    const index = Number(button.dataset.experimentIndex);
    loadSomExperiment(index);
});

// permitir selecionar celulas dos mapas
somElements.activationMap.addEventListener("click", event => {
    if (!somModel) return;

    const canvas = somElements.activationMap.querySelector("canvas");
    if (!canvas) return;

    const rect = canvas.getBoundingClientRect();
    const x = event.clientX - rect.left;
    const y = event.clientY - rect.top;

    const col = Math.floor((x / rect.width) * somModel.size);
    const row = Math.floor((y / rect.height) * somModel.size);

    if (
        row >= 0 &&
        row < somModel.size &&
        col >= 0 &&
        col < somModel.size
    ) {
        showSomCell(row * somModel.size + col);
        renderSomComponentPlane();
    }
});

// menu para alternar entre os desafios
const menuToggle = document.getElementById("menu-toggle");
const menuDropdown = document.getElementById("menu-dropdown");
const menuOptions = document.querySelectorAll(".menu-option");
const supervisedView = document.getElementById("supervised-view");
const unsupervisedView = document.getElementById("unsupervised-view");

menuToggle.addEventListener("click", () => {
    const isOpen = menuDropdown.hidden;
    menuDropdown.hidden = !isOpen;
    menuToggle.setAttribute("aria-expanded", String(isOpen));
});

menuOptions.forEach(option => {
    option.addEventListener("click", () => {
        const challenge = option.dataset.challenge;
        const showSupervised = challenge === "supervised";

        supervisedView.hidden = !showSupervised;
        unsupervisedView.hidden = showSupervised;

        menuOptions.forEach(item => {
            item.classList.toggle("active", item === option);
        });

        menuDropdown.hidden = true;
        menuToggle.setAttribute("aria-expanded", "false");

        if (showSupervised) {
            drawLossChart();
            drawTestChart();
        }
    });
});

document.addEventListener("click", event => {
    if (!event.target.closest(".challenge-menu")) {
        menuDropdown.hidden = true;
        menuToggle.setAttribute("aria-expanded", "false");
    }
});

// inicializar laboratorio
async function initializeLab() {
    trainButton.disabled = true;
    classifyButton.disabled = true;
    resetTestsButton.disabled = true;
    somElements.trainButton.disabled = true;
    somElements.resetButton.disabled = true;
    somElements.compareButton.disabled = true;

    try {
        if (typeof tf === "undefined") {
            throw new Error("TensorFlow.js nao foi carregado.");
        }

        await tf.ready();
        await loadDataset();
    } catch (error) {
        console.error("Erro na inicializacao:", error);
        predictionDisplay.textContent =
            "Erro ao iniciar o laboratorio: " + error.message;
        trainButton.disabled = true;
    }

    await loadSomData();
}

initializeLab();