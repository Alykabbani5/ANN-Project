import React, { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import {
    Moon,
    Sun,
    Play,
    Cpu,
    BarChart3,
    Database,
    Activity,
    Download,
} from "lucide-react";
import {
    BarChart,
    Bar,
    XAxis,
    YAxis,
    Tooltip,
    ResponsiveContainer,
    LineChart,
    Line,
    CartesianGrid,
} from "recharts";
import "./style.css";
import History from "./pages/History";

const API = "http://127.0.0.1:8000";

function App() {
    const [dark, setDark] = useState(false);
    const [model, setModel] = useState("ann");
    const [samples, setSamples] = useState(1000);
    const [epochs, setEpochs] = useState(3);
    const [batchSize, setBatchSize] = useState(32);
    const [bertMaxLength, setBertMaxLength] = useState(512);
    const [deviceChoice, setDeviceChoice] = useState("auto");
    const [health, setHealth] = useState(null);
    const [job, setJob] = useState(null);
    const [result, setResult] = useState(null);
    const [statusText, setStatusText] = useState("Ready");
    const [history, setHistory] = useState([]);

    useEffect(() => {
        fetch(`${API}/api/health`)
            .then((r) => r.json())
            .then(setHealth)
            .catch(() => setHealth(null));
    }, []);

    const loadHistory = async () => {
        try {
            const response = await fetch(`${API}/api/history`);
            const data = await response.json();
            setHistory(data);
        } catch (error) {
            console.error("Failed to load history:", error);
        }
    };

    useEffect(() => {
        loadHistory();
    }, []);

    useEffect(() => {
        if (!job || job.status === "completed" || job.status === "failed") return;

        const timer = setInterval(async () => {
            const res = await fetch(`${API}/api/status/${job.job_id}`);
            const data = await res.json();

            setJob({ ...data, job_id: job.job_id });
            setStatusText(data.status || "running");

            if (data.status === "completed") {
                setResult(data.result);
                loadHistory();
            }
        }, 2000);

        return () => clearInterval(timer);
    }, [job]);

    const scrollToSection = (id) => {
        const section = document.getElementById(id);

        if (section) {
            section.scrollIntoView({ behavior: "smooth" });
        }
    };

    const runTraining = async () => {
        setResult(null);
        setStatusText("Starting training...");

        const res = await fetch(`${API}/api/train`, {
            method: "POST",
            headers: {
                "Content-Type": "application/json",
            },
            body: JSON.stringify({
                model_name: model,
                samples_per_class: Number(samples),
                epochs: Number(epochs),
                batch_size: Number(batchSize),
                bert_max_length: Number(bertMaxLength),
                device_choice: deviceChoice,
            }),
        });

        const data = await res.json();
        setJob({ job_id: data.job_id, status: "queued" });
    };

    const exportReport = async () => {
        try {
            const response = await fetch(`${API}/api/export`);
            const text = await response.text();

            const blob = new Blob([text], {
                type: "text/plain;charset=utf-8",
            });

            const url = window.URL.createObjectURL(blob);

            const link = document.createElement("a");
            link.href = url;
            link.download = "experiment_history_report.txt";

            document.body.appendChild(link);
            link.click();
            document.body.removeChild(link);

            window.URL.revokeObjectURL(url);
        } catch (error) {
            console.error("Export failed:", error);
        }
    };

    const classData =
        result?.label_names?.map((name) => ({
            name,
            samples: Number(samples),
        })) || [];

    const lossData =
        result?.losses?.map((loss, i) => ({
            epoch: `Epoch ${i + 1}`,
            loss,
        })) || [];

    const comparisonData = result
        ? [
            { name: "Accuracy", value: result.accuracy },
            { name: "Macro F1", value: result.macro_f1 },
        ]
        : [];

    return (
        <div className={dark ? "app dark" : "app"}>
            <header className="topbar">
                <div className="brand">
                    <div className="logo">AI</div>
                    <strong>ANN Arabic NLP</strong>
                </div>

                <nav>
                    <button onClick={() => scrollToSection("overview")}>Overview</button>
                    <button onClick={() => scrollToSection("training")}>Training</button>
                    <button onClick={() => scrollToSection("models")}>Models</button>
                    <button onClick={() => scrollToSection("results")}>Results</button>
                    <button onClick={() => scrollToSection("history")}>History</button>
                    <button onClick={() => scrollToSection("deployment")}>
                        Deployment
                    </button>
                </nav>

                <button className="icon-btn" onClick={() => setDark(!dark)}>
                    {dark ? <Sun size={18} /> : <Moon size={18} />}
                </button>
            </header>

            <main>
                <section id="overview" className="hero">
                    <div>
                        <h1>Analytics Overview</h1>
                        <p>
                            Professional dashboard for SANAD Arabic classification using ANN,
                            LSTM and AraModernBERT.
                        </p>
                    </div>

                    <button className="export" onClick={exportReport}>
                        <Download size={16} />
                        Export Report
                    </button>
                </section>

                <section className="grid metrics">
                    <div className="card metric">
                        <Database size={22} />
                        <p>Total Selected Samples</p>
                        <h2>{Number(samples) * 7}</h2>
                        <span>{samples} samples per class</span>
                    </div>

                    <div className="card metric">
                        <Cpu size={22} />
                        <p>Compute Device</p>
                        <h2>
                            {deviceChoice === "auto"
                                ? health?.cuda_available
                                    ? "AUTO: GPU"
                                    : "AUTO: CPU"
                                : deviceChoice.toUpperCase()}
                        </h2>
                        <span>{health?.device || "Backend not connected"}</span>
                    </div>

                    <div className="card metric">
                        <Activity size={22} />
                        <p>Job Status</p>
                        <h2>{statusText}</h2>
                        <span>
                            {job?.job_id ? `Job: ${job.job_id.slice(0, 8)}` : "No job running"}
                        </span>
                    </div>

                    <div className="card metric">
                        <BarChart3 size={22} />
                        <p>Latest Accuracy</p>
                        <h2>{result ? `${(result.accuracy * 100).toFixed(2)}%` : "--"}</h2>
                        <span>
                            Macro F1:{" "}
                            {result ? `${(result.macro_f1 * 100).toFixed(2)}%` : "--"}
                        </span>
                    </div>
                </section>

                <section id="training" className="dashboard">
                    <div className="card controls">
                        <h3>Training Controls</h3>

                        <label>Model</label>
                        <select value={model} onChange={(e) => setModel(e.target.value)}>
                            <option value="tfidf">TF-IDF + Logistic Regression</option>
                            <option value="ann">Feedforward ANN</option>
                            <option value="lstm">LSTM / RNN</option>
                            <option value="aramodernbert">AraModernBERT Transformer</option>
                        </select>

                        <label>Samples per class</label>
                        <input
                            type="number"
                            min="1"
                            value={samples}
                            onChange={(e) => setSamples(e.target.value)}
                        />

                        <label>Epochs</label>
                        <input
                            type="number"
                            min="1"
                            value={epochs}
                            onChange={(e) => setEpochs(e.target.value)}
                        />

                        <label>Batch size</label>
                        <input
                            type="number"
                            min="1"
                            value={batchSize}
                            onChange={(e) => setBatchSize(e.target.value)}
                        />

                        <label>Compute Device</label>
                        <select
                            value={deviceChoice}
                            onChange={(e) => setDeviceChoice(e.target.value)}
                        >
                            <option value="auto">Auto Detect</option>
                            <option value="gpu">GPU / CUDA</option>
                            <option value="cpu">CPU</option>
                        </select>

                        {model === "aramodernbert" && (
                            <>
                                <label>BERT max length</label>
                                <select
                                    value={bertMaxLength}
                                    onChange={(e) => setBertMaxLength(e.target.value)}
                                >
                                    <option value={512}>512 tokens</option>
                                    <option value={1024}>1024 tokens</option>
                                    <option value={2048}>2048 tokens</option>
                                    <option value={8192}>8192 tokens</option>
                                </select>

                                <p className="hint">
                                    For GTX 1650 Ti, use 512 tokens and a small sample size first.
                                </p>
                            </>
                        )}

                        <button className="run" onClick={runTraining}>
                            <Play size={16} />
                            Start Training
                        </button>
                    </div>

                    <div className="card chart-card wide">
                        <h3>Class Distribution</h3>

                        <ResponsiveContainer width="100%" height={280}>
                            <BarChart data={classData}>
                                <XAxis dataKey="name" />
                                <YAxis />
                                <Tooltip />
                                <Bar dataKey="samples" radius={[8, 8, 0, 0]} />
                            </BarChart>
                        </ResponsiveContainer>
                    </div>

                    <div id="results" className="card chart-card">
                        <h3>Model Metrics</h3>

                        <ResponsiveContainer width="100%" height={260}>
                            <BarChart data={comparisonData}>
                                <XAxis dataKey="name" />
                                <YAxis domain={[0, 1]} />
                                <Tooltip />
                                <Bar dataKey="value" radius={[8, 8, 0, 0]} />
                            </BarChart>
                        </ResponsiveContainer>
                    </div>

                    <div className="card chart-card">
                        <h3>Training Loss</h3>

                        <ResponsiveContainer width="100%" height={260}>
                            <LineChart data={lossData}>
                                <CartesianGrid strokeDasharray="3 3" />
                                <XAxis dataKey="epoch" />
                                <YAxis />
                                <Tooltip />
                                <Line type="monotone" dataKey="loss" strokeWidth={3} dot />
                            </LineChart>
                        </ResponsiveContainer>
                    </div>
                </section>

                {result && (
                    <section className="card report">
                        <h3>Classification Report</h3>
                        <pre>{result.report}</pre>
                    </section>
                )}

                <section id="models" className="card methodology">
                    <h3>Models Used</h3>

                    <p>
                        This project compares four approaches on the SANAD Arabic news
                        dataset: TF-IDF with Logistic Regression, Feedforward ANN, LSTM/RNN,
                        and AraModernBERT as the Transformer-based model.
                    </p>

                    <ul>
                        <li>
                            <strong>TF-IDF + Logistic Regression:</strong> traditional machine
                            learning baseline.
                        </li>
                        <li>
                            <strong>ANN:</strong> feedforward neural network trained on TF-IDF
                            features.
                        </li>
                        <li>
                            <strong>LSTM/RNN:</strong> sequence model that processes Arabic
                            text as word sequences.
                        </li>
                        <li>
                            <strong>AraModernBERT:</strong> Transformer model for Arabic text
                            understanding and classification.
                        </li>
                    </ul>
                </section>

                <section className="card methodology">
                    <h3>Discussion-Ready Methodology</h3>

                    <p>
                        This system compares traditional machine learning, neural networks,
                        recurrent models, and Transformer-based learning on the SANAD Arabic
                        news dataset. The dashboard controls sample size, epochs, batch
                        size, device selection, and model choice, while the backend executes
                        training and returns evaluation metrics.
                    </p>
                </section>

                <section id="history" className="card methodology">
                    <div
                        style={{
                            display: "flex",
                            justifyContent: "space-between",
                            alignItems: "center",
                            marginBottom: "20px",
                        }}
                    >
                        <h3>Experiment History</h3>

                        <button className="export" onClick={exportReport}>
                            <Download size={16} />
                            Export History
                        </button>
                    </div>

                    {history.length === 0 ? (
                        <p>No saved experiments yet. Run training first.</p>
                    ) : (
                        <div style={{ overflowX: "auto" }}>
                            <table
                                style={{
                                    width: "100%",
                                    borderCollapse: "collapse",
                                }}
                            >
                                <thead>
                                    <tr>
                                        <th>ID</th>
                                        <th>Date</th>
                                        <th>Model</th>
                                        <th>Accuracy</th>
                                        <th>Macro F1</th>
                                        <th>Precision</th>
                                        <th>Recall</th>
                                        <th>Samples</th>
                                        <th>Epochs</th>
                                        <th>Batch</th>
                                        <th>Requested Device</th>
                                        <th>Used Device</th>
                                    </tr>
                                </thead>

                                <tbody>
                                    {history.map((exp) => (
                                        <tr key={exp.id}>
                                            <td>{exp.id}</td>
                                            <td>{exp.timestamp}</td>
                                            <td>{exp.model}</td>
                                            <td>{exp.accuracy}%</td>
                                            <td>{exp.macro_f1}%</td>
                                            <td>{exp.precision}%</td>
                                            <td>{exp.recall}%</td>
                                            <td>{exp.total_samples}</td>
                                            <td>{exp.epochs}</td>
                                            <td>{exp.batch_size}</td>
                                            <td>{exp.device_choice}</td>
                                            <td>{exp.device}</td>
                                        </tr>
                                    ))}
                                </tbody>
                            </table>
                        </div>
                    )}
                </section>

                <section id="deployment" className="card methodology">
                    <h3>Deployment Plan</h3>

                    <p>
                        The project is ready for deployment using a React frontend and a
                        FastAPI backend. The frontend communicates with the backend through
                        API endpoints such as <code>/api/train</code>,{" "}
                        <code>/api/status</code>, and <code>/api/health</code>.
                    </p>

                    <p>
                        In deployment, the React frontend can be hosted on Vercel or Netlify,
                        while the FastAPI backend can be deployed on Render, Railway, or an
                        independent cloud server with GPU support.
                    </p>
                </section>
            </main>
        </div>
    );
}

createRoot(document.getElementById("root")).render(<App />);