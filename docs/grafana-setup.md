# Grafana + Prometheus Setup (DGX Spark)

System metrics monitoring with Grafana, Prometheus, and node-exporter installed directly on the host.

## Install

Save the script below as `setup.sh`, then run:

```bash
# as root
sudo bash setup.sh

# or if already root
bash setup.sh
```

### setup.sh

```bash
#!/bin/bash
set -e

# 1. Prometheus + node-exporter
apt-get update
apt-get install -y prometheus prometheus-node-exporter

systemctl enable --now prometheus
systemctl enable --now prometheus-node-exporter

# 2. Grafana
apt-get install -y apt-transport-https software-properties-common wget
wget -q -O - https://packages.grafana.com/gpg.key | apt-key add -
echo "deb https://packages.grafana.com/oss/deb stable main" > /etc/apt/sources.list.d/grafana.list
apt-get update && apt-get install -y grafana
systemctl enable --now grafana-server

echo ""
echo "Done. Open http://localhost:3000 (admin/admin)"
```

## Configure Grafana

1. Open `http://localhost:3000` and log in with `admin` / `admin`
2. **Add data source:** Connections > Data sources > Add > Prometheus
   - URL: `http://localhost:9090`
   - Click Save & test
3. **Import dashboard:** Dashboards > Import > ID `1860` > Load > select Prometheus source > Import
grafana: http://localhost:3071/dashboards

## Check services are running

```bash
systemctl status prometheus
systemctl status prometheus-node-exporter
systemctl status grafana-server
```

## GPU Temperature

The metric `gpu_temperature_celsius` is exposed automatically by `prometheus-node-exporter` on DGX Spark (port 9100, job `node`). No extra service needed.

It's added as a custom panel in the Node Exporter Full dashboard (ID 1860) at `http://localhost:3071/dashboards`.

To restart all services if metrics stop appearing:

```bash
sudo systemctl restart prometheus prometheus-node-exporter grafana-server
```

## OOM kills

In the Node Exporter Full dashboard, the metric `node_vmstat_oom_kill` tracks OOM kills over time. This is the most useful signal for crash diagnostics.
