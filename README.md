starting the backend: uvicorn apps.api_gateway.main:app --reload --port 8000

starting frontend: npm run dev

starting docker postgres image: docker run -dt --name vishweshpg1 -e POSTGRES_USER=vishweshpg -e POSTGRES_PASSWORD=<password> -e POSTGRES_DB=adaptive_gateway --network host -p 5432:5432 -d postgres