import { useEffect, useState } from "react";

function History() {
    const [history, setHistory] = useState([]);

    const loadHistory = async () => {
        const response = await fetch("http://127.0.0.1:8000/api/history");
        const data = await response.json();
        setHistory(data);
    };

    const exportReport = async () => {
        const response = await fetch("http://127.0.0.1:8000/api/export");
        const text = await response.text();

        const blob = new Blob([text], { type: "text/plain" });
        const url = window.URL.createObjectURL(blob);

        const a = document.createElement("a");
        a.href = url;
        a.download = "experiment_history_report.txt";
        a.click();

        window.URL.revokeObjectURL(url);
    };

    useEffect(() => {
        loadHistory();
    }, []);

    return (
        <div className="page">
            <div className="page-header">
                <div>
                    <h1>Experiment History</h1>
                    <p>Saved training experiments from previous model tests.</p>
                </div>

                <button onClick={exportReport}>
                    Export Report
                </button>
            </div>

            {history.length === 0 ? (
                <p>No experiments saved yet.</p>
            ) : (
                <table>
                    <thead>
                        <tr>
                            <th>ID</th>
                            <th>Date</th>
                            <th>Model</th>
                            <th>Samples/Class</th>
                            <th>Total Samples</th>
                            <th>Accuracy</th>
                            <th>Macro F1</th>
                            <th>Precision</th>
                            <th>Recall</th>
                            <th>Device</th>
                        </tr>
                    </thead>

                    <tbody>
                        {history.map((exp) => (
                            <tr key={exp.id}>
                                <td>{exp.id}</td>
                                <td>{exp.timestamp}</td>
                                <td>{exp.model}</td>
                                <td>{exp.samples_per_class}</td>
                                <td>{exp.total_samples}</td>
                                <td>{exp.accuracy}%</td>
                                <td>{exp.macro_f1}%</td>
                                <td>{exp.precision}%</td>
                                <td>{exp.recall}%</td>
                                <td>{exp.device}</td>
                            </tr>
                        ))}
                    </tbody>
                </table>
            )}
        </div>
    );
}

export default History;