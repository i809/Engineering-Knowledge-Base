#!/bin/bash
set -e

if [ -z "${AIRFLOW_ADMIN_USERNAME:-}" ] || [ -z "${AIRFLOW_ADMIN_PASSWORD:-}" ]; then
    echo "AIRFLOW_ADMIN_USERNAME and AIRFLOW_ADMIN_PASSWORD must be set" >&2
    exit 1
fi
if [ "$AIRFLOW_ADMIN_USERNAME" = "admin" ] || [ "$AIRFLOW_ADMIN_PASSWORD" = "admin" ]; then
    echo "Refusing default Airflow admin credentials; set non-default values" >&2
    exit 1
fi

# Clean up any existing PID files and processes
echo "Cleaning up any existing Airflow processes..."
pkill -f "airflow webserver" || true
pkill -f "airflow scheduler" || true
rm -f /opt/airflow/airflow-webserver.pid
rm -f /opt/airflow/airflow-scheduler.pid

# Wait a moment for processes to fully terminate
sleep 2

# Initialize Airflow database
echo "Initializing Airflow database..."
airflow db init

# Create or update the configured admin user from environment credentials
echo "Ensuring the configured Airflow admin user..."
if airflow users list -o json | python -c 'import json, sys; users = json.load(sys.stdin); sys.exit(0 if any(user.get("username") == sys.argv[1] for user in users) else 1)' "$AIRFLOW_ADMIN_USERNAME"; then
    echo "Updating password for existing admin user..."
    airflow users reset-password \
        --username "$AIRFLOW_ADMIN_USERNAME" \
        --password "$AIRFLOW_ADMIN_PASSWORD"
else
    echo "Creating admin user..."
    airflow users create \
        --username "$AIRFLOW_ADMIN_USERNAME" \
        --firstname Admin \
        --lastname User \
        --role Admin \
        --email admin@example.com \
        --password "$AIRFLOW_ADMIN_PASSWORD"
fi

# Remove a legacy default admin account that may exist in an old metadata volume
if airflow users list -o json | python -c 'import json, sys; users = json.load(sys.stdin); sys.exit(0 if any(user.get("username") == "admin" for user in users) else 1)'; then
    echo "Deleting legacy default Airflow admin user..."
    airflow users delete --username admin
fi

# Start webserver and scheduler
echo "Starting Airflow webserver and scheduler..."
airflow webserver --port 8080 --daemon &
airflow scheduler