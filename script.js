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
const cumulativeAccuracyDisplay =
    document.getElementById("cumulative-accuracy");

const testChartDisplay =
    document.getElementById("test-progress-chart");


// criar canvas em alta definicao
function createChartCanvas(container, chartHeight) {
    const canvas = document.createElement("canvas");

    const styles = window.getComputedStyle(container);

    const paddingLeft = parseFloat(styles.paddingLeft) || 0;
    const paddingRight = parseFloat(styles.paddingRight) || 0;

    const width = Math.max(
        1,
        container.clientWidth - paddingLeft - paddingRight
    );

    const pixelRatio = Math.min(
        window.devicePixelRatio || 1,
        3
    );

    canvas.width = Math.round(width * pixelRatio);
    canvas.height = Math.round(chartHeight * pixelRatio);

    canvas.style.width = "100%";
    canvas.style.setProperty(
        "height",
        chartHeight + "px",
        "important"
    );
    canvas.style.display = "block";

    const ctx = canvas.getContext("2d");

    ctx.setTransform(
        pixelRatio,
        0,
        0,
        pixelRatio,
        0,
        0
    );

    container.innerHTML = "";
    container.appendChild(canvas);

    return {
        canvas,
        ctx,
        width,
        height: chartHeight
    };
}


// carregar base de dados
async function loadDataset() {
    try {
        predictionDisplay.textContent = "Carregando base de dados...";

        const response = await fetch("./data/digits.json");

        if (!response.ok) {
            throw new Error("Nao foi possivel carregar digits.json.");
        }

        dataset = await response.json();

        if (
            !dataset.X_train ||
            !dataset.y_train ||
            !dataset.X_test ||
            !dataset.y_test
        ) {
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

        predictionDisplay.textContent =
            "Erro ao carregar a base: " + error.message;

        console.error(error);
    }
}


// mostrar imagem da base
function showDigit() {
    if (!dataset || sampleIndex >= dataset.X_test.length) {
        return;
    }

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
    caption.textContent =
        `Imagem ${sampleIndex + 1} de ${dataset.X_test.length}`;

    digitDisplay.appendChild(caption);
}


// atualizar arquitetura
function updateArchitecture() {
    const neurons = Number(
        document.getElementById("neurons").value
    );

    const activation =
        document.getElementById("activation").value;

    networkDisplay.innerHTML = `
        <div style="text-align:center; width:100%">
            <div style="
                display:flex;
                justify-content:space-around;
                align-items:center;
                gap:12px;
                flex-wrap:wrap;
            ">
                <div>
                    <strong style="
                        color:#4263eb;
                        font-size:36px;
                        display:block;
                        line-height:1.2;
                    ">64</strong>
                    <p style="font-size:13px; margin-top:6px">
                        Entradas
                    </p>
                </div>

                <div>
                    <strong style="
                        color:#8b5cf6;
                        font-size:36px;
                        display:block;
                        line-height:1.2;
                    ">${neurons}</strong>
                    <p style="font-size:13px; margin-top:6px">
                        Camada oculta
                    </p>
                </div>

                <div>
                    <strong style="
                        color:#10b981;
                        font-size:36px;
                        display:block;
                        line-height:1.2;
                    ">10</strong>
                    <p style="font-size:13px; margin-top:6px">
                        Saidas
                    </p>
                </div>
            </div>

            <p style="
                margin-top:20px;
                font-size:13px;
                font-weight:600;
                color:#64748b;
            ">
                MLP · ${activation.toUpperCase()}
            </p>
        </div>
    `;
}


// controles
document.getElementById("epochs").addEventListener("input", (event) => {
    document.getElementById("epochs-value").textContent =
        event.target.value;
});

document.getElementById("neurons").addEventListener("input", (event) => {
    document.getElementById("neurons-value").textContent =
        event.target.value;

    updateArchitecture();
});

document.getElementById("activation").addEventListener(
    "change",
    updateArchitecture
);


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
            middleX,
            current.y,
            middleX,
            next.y,
            next.x,
            next.y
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
    const { ctx, width, height } =
        createChartCanvas(chartDisplay, 260);

    const left = 55;
    const right = 25;
    const top = 25;
    const bottom = 45;

    const chartWidth = width - left - right;
    const chartHeight = height - top - bottom;

    ctx.clearRect(0, 0, width, height);

    if (trainingLosses.length === 0) {
        ctx.fillStyle = "#94a3b8";
        ctx.font = "14px Arial";
        ctx.textAlign = "center";

        ctx.fillText(
            "O grafico aparecera durante o treinamento",
            width / 2,
            height / 2
        );

        ctx.textAlign = "left";
        return;
    }

    const maxLoss = Math.max(...trainingLosses, 0.1) * 1.15;
    const minLoss = 0;

    // linhas de referencia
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

    // calcular pontos
    const points = trainingLosses.map((value, index) => {
        const x = trainingLosses.length === 1
            ? left + chartWidth / 2
            : left +
                (index / (trainingLosses.length - 1)) * chartWidth;

        const y = top + chartHeight -
            ((value - minLoss) / (maxLoss - minLoss)) * chartHeight;

        return { x, y };
    });

    // area preenchida
    if (points.length > 1) {
        const gradient = ctx.createLinearGradient(
            0,
            top,
            0,
            height - bottom
        );

        gradient.addColorStop(0, "rgba(66, 99, 235, 0.25)");
        gradient.addColorStop(1, "rgba(66, 99, 235, 0.01)");

        ctx.beginPath();
        ctx.moveTo(points[0].x, height - bottom);

        points.forEach(point => {
            ctx.lineTo(point.x, point.y);
        });

        ctx.lineTo(
            points[points.length - 1].x,
            height - bottom
        );

        ctx.closePath();
        ctx.fillStyle = gradient;
        ctx.fill();
    }

    // linha principal
    const lineGradient = ctx.createLinearGradient(
        left,
        0,
        width - right,
        0
    );

    lineGradient.addColorStop(0, "#4263eb");
    lineGradient.addColorStop(1, "#8b5cf6");

    ctx.lineWidth = 3;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.strokeStyle = lineGradient;

    drawSmoothLine(ctx, points);

    // pontos das epocas
    drawChartPoints(ctx, points, "#4263eb");

    // eixos
    ctx.fillStyle = "#8491a5";
    ctx.font = "11px Arial";
    ctx.textAlign = "center";

    ctx.fillText("Epocas", width / 2, height - 8);

    ctx.textAlign = "left";
    ctx.fillText("LOSS", left, 13);

    // destacar ultimo valor
    const lastValue = trainingLosses[trainingLosses.length - 1];

    ctx.textAlign = "right";
    ctx.fillStyle = "#4263eb";
    ctx.font = "bold 13px Arial";

    ctx.fillText(
        `Atual: ${lastValue.toFixed(4)}`,
        width - right,
        14
    );

    ctx.textAlign = "left";

    // numeracao das epocas
    ctx.fillStyle = "#94a3b8";
    ctx.font = "11px Arial";

    if (trainingLosses.length > 1) {
        ctx.textAlign = "left";
        ctx.fillText("1", left, height - 23);

        ctx.textAlign = "right";
        ctx.fillText(
            String(trainingLosses.length),
            width - right,
            height - 23
        );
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

    cumulativeAccuracyDisplay.textContent =
        cumulativeAccuracy.toFixed(1) + "%";

    resetTestsButton.disabled = testedCount === 0;

    if (dataset) {
        classifyButton.disabled =
            !model || isTraining || sampleIndex >= dataset.X_test.length;
    }
}


// desenhar grafico da acuracia acumulada
function drawTestChart() {
    const { ctx, width, height } =
        createChartCanvas(testChartDisplay, 280);

    const left = 55;
    const right = 25;
    const top = 30;
    const bottom = 48;

    const chartWidth = width - left - right;
    const chartHeight = height - top - bottom;

    ctx.clearRect(0, 0, width, height);

    // linhas de referencia
    ctx.font = "11px Arial";
    ctx.fillStyle = "#94a3b8";
    ctx.strokeStyle = "#edf0f5";
    ctx.lineWidth = 1;

    [0, 25, 50, 75, 100].forEach(value => {
        const y = top + chartHeight -
            (value / 100) * chartHeight;

        ctx.beginPath();
        ctx.moveTo(left, y);
        ctx.lineTo(width - right, y);
        ctx.stroke();

        ctx.textAlign = "right";
        ctx.fillText(value + "%", left - 10, y + 4);
    });

    // eixos
    ctx.strokeStyle = "#d8deea";
    ctx.lineWidth = 1;

    ctx.beginPath();
    ctx.moveTo(left, top);
    ctx.lineTo(left, height - bottom);
    ctx.lineTo(width - right, height - bottom);
    ctx.stroke();

    // titulos
    ctx.fillStyle = "#8491a5";
    ctx.font = "11px Arial";
    ctx.textAlign = "left";
    ctx.fillText("ACURACIA", left, 15);

    ctx.textAlign = "center";
    ctx.fillText(
        "Imagens classificadas",
        left + chartWidth / 2,
        height - 9
    );

    if (accuracyHistory.length === 0) {
        ctx.fillStyle = "#94a3b8";
        ctx.font = "14px Arial";
        ctx.textAlign = "center";

        ctx.fillText(
            "Classifique imagens para acompanhar a evolucao",
            width / 2,
            height / 2
        );

        ctx.textAlign = "left";
        return;
    }

    const maxTests = Math.max(accuracyHistory.length, 10);

    // calcular pontos
    const points = accuracyHistory.map((value, index) => {
        const x = left +
            (index / Math.max(maxTests - 1, 1)) * chartWidth;

        const y = top + chartHeight -
            (value / 100) * chartHeight;

        return { x, y };
    });

    // area preenchida
    if (points.length > 1) {
        const gradient = ctx.createLinearGradient(
            0,
            top,
            0,
            height - bottom
        );

        gradient.addColorStop(0, "rgba(139, 92, 246, 0.22)");
        gradient.addColorStop(1, "rgba(66, 99, 235, 0.01)");

        ctx.beginPath();
        ctx.moveTo(points[0].x, height - bottom);

        points.forEach(point => {
            ctx.lineTo(point.x, point.y);
        });

        ctx.lineTo(
            points[points.length - 1].x,
            height - bottom
        );

        ctx.closePath();
        ctx.fillStyle = gradient;
        ctx.fill();
    }

    // linha principal
    const lineGradient = ctx.createLinearGradient(
        left,
        0,
        width - right,
        0
    );

    lineGradient.addColorStop(0, "#4263eb");
    lineGradient.addColorStop(1, "#8b5cf6");

    ctx.strokeStyle = lineGradient;
    ctx.lineWidth = 3;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";

    drawSmoothLine(ctx, points);

    // pontos do grafico
    drawChartPoints(ctx, points, "#8b5cf6");

    // identificacao dos testes
    ctx.fillStyle = "#94a3b8";
    ctx.font = "11px Arial";

    ctx.textAlign = "left";
    ctx.fillText("1", left, height - 25);

    ctx.textAlign = "right";
    ctx.fillText(
        String(accuracyHistory.length),
        points[points.length - 1].x,
        height - 25
    );

    // destacar acuracia atual
    const currentAccuracy =
        accuracyHistory[accuracyHistory.length - 1];

    ctx.fillStyle = "#8b5cf6";
    ctx.font = "bold 13px Arial";
    ctx.textAlign = "right";

    ctx.fillText(
        `Atual: ${currentAccuracy.toFixed(1)}%`,
        width - right,
        15
    );

    ctx.textAlign = "left";
}


// redesenhar graficos quando a tela mudar de tamanho
window.addEventListener("resize", () => {
    drawLossChart();
    drawTestChart();
});


// reiniciar contagem dos testes
function resetTests() {
    if (!model || !dataset || isTraining) {
        return;
    }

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


// treinar rede neural
async function trainModel() {
    if (!dataset || isTraining) {
        return;
    }

    if (typeof tf === "undefined") {
        predictionDisplay.textContent =
            "Erro: TensorFlow.js nao foi carregado.";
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

        const epochs = Number(
            document.getElementById("epochs").value
        );

        const neurons = Number(
            document.getElementById("neurons").value
        );

        const learningRate = Number(
            document.getElementById("learning-rate").value
        );

        const activation =
            document.getElementById("activation").value;

        // preparar dados
        xTrain = tf.tensor2d(dataset.X_train, undefined, "float32");
        yTrain = tf.tensor1d(dataset.y_train, "float32");

        xTest = tf.tensor2d(dataset.X_test, undefined, "float32");
        yTest = tf.tensor1d(dataset.y_test, "float32");

        // criar modelo
        if (model) {
            model.dispose();
        }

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

        // configurar aprendizado
        model.compile({
            optimizer: tf.train.adam(learningRate),
            loss: "sparseCategoricalCrossentropy",
            metrics: ["accuracy"]
        });

        updateArchitecture();

        predictionDisplay.textContent = "Treinamento iniciado...";

        await tf.nextFrame();

        // executar treinamento
        await model.fit(xTrain, yTrain, {
            epochs: epochs,
            batchSize: 32,
            shuffle: true,

            callbacks: {
                onEpochEnd: async (epoch, logs) => {
                    trainingLosses.push(logs.loss);

                    drawLossChart();

                    trainButton.textContent =
                        `Treinando... ${epoch + 1}/${epochs}`;

                    predictionDisplay.textContent =
                        `Aprendendo... Epoca ${epoch + 1} de ${epochs}`;

                    await tf.nextFrame();
                }
            }
        });

        // avaliar modelo em toda a base de teste
        evaluation = model.evaluate(xTest, yTest);

        const testLoss = (await evaluation[0].data())[0];
        const testAccuracy = (await evaluation[1].data())[0];

        accuracyDisplay.textContent =
            (testAccuracy * 100).toFixed(2) + "%";

        lossDisplay.textContent = testLoss.toFixed(4);

        predictionDisplay.textContent =
            "Treinamento concluido! Clique em classificar para comecar os testes.";

        showDigit();

        updateTestMetrics();
        drawTestChart();

        classifyButton.disabled = false;

    } catch (error) {
        console.error("Erro no treinamento:", error);

        predictionDisplay.textContent =
            "Erro no treinamento: " + error.message;

    } finally {
        if (evaluation.length) {
            evaluation.forEach(tensor => tensor.dispose());
        }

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
    if (
        !model ||
        !dataset ||
        isTraining ||
        sampleIndex >= dataset.X_test.length
    ) {
        return;
    }

    classifyButton.disabled = true;

    let input;
    let prediction;

    try {
        showDigit();

        input = tf.tensor2d([
            dataset.X_test[sampleIndex]
        ]);

        prediction = model.predict(input);

        const probabilities = await prediction.data();

        const predictedDigit = probabilities.indexOf(
            Math.max(...probabilities)
        );

        const realDigit = dataset.y_test[sampleIndex];

        const wasCorrect = predictedDigit === realDigit;

        // atualizar contagem dos testes
        testedCount++;

        if (wasCorrect) {
            correctCount++;
        } else {
            errorCount++;
        }

        const cumulativeAccuracy =
            (correctCount / testedCount) * 100;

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
                        <div class="probability-fill"
                            style="width:${probability * 100}%">
                        </div>
                    </div>
                </div>
            `).join("");

        predictionDisplay.innerHTML = `
            <div style="width:100%">
                <h2 style="
                    text-align:center;
                    color:#4263eb;
                    margin-bottom:6px;
                ">
                    Previsao: ${predictedDigit}
                </h2>

                <p style="text-align:center; margin-bottom:14px">
                    Digito correto: ${realDigit}
                    ·
                    ${wasCorrect ? "Acertou!" : "Nao acertou"}
                </p>

                <h4 style="margin-bottom:10px">
                    Probabilidade por classe
                </h4>

                ${probabilityBars}
            </div>
        `;

        sampleIndex++;

        if (sampleIndex < dataset.X_test.length) {
            showDigit();
        } else {
            digitDisplay.innerHTML = `
                <p style="text-align:center; padding:25px">
                    Todas as imagens da base de teste foram classificadas.
                </p>
            `;

            predictionDisplay.innerHTML += `
                <p style="
                    text-align:center;
                    margin-top:18px;
                    font-weight:600;
                    color:#4263eb;
                ">
                    Teste concluido! Voce classificou todas as imagens.
                </p>
            `;
        }

    } catch (error) {
        console.error("Erro na classificacao:", error);

        predictionDisplay.textContent =
            "Erro na classificacao: " + error.message;

    } finally {
        if (input) input.dispose();
        if (prediction) prediction.dispose();

        updateTestMetrics();
    }
}


// disponibilizar funcoes para os botoes
window.trainModel = trainModel;
window.classifyDigit = classifyDigit;


// inicializar laboratorio
async function initializeLab() {
    trainButton.disabled = true;
    classifyButton.disabled = true;
    resetTestsButton.disabled = true;

    try {
        if (typeof tf === "undefined") {
            throw new Error("TensorFlow.js nao foi carregado.");
        }

        await tf.ready();
        await loadDataset();

        if (!dataset) {
            trainButton.disabled = true;
        }

    } catch (error) {
        console.error("Erro na inicializacao:", error);

        predictionDisplay.textContent =
            "Erro ao iniciar o laboratorio: " + error.message;

        trainButton.disabled = true;
    }
}

initializeLab();
