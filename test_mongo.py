from pymongo import MongoClient

# Replace with your Atlas admin credentials
conn_str = "mongodb+srv://attendance_user:Password123@cluster0.uvadz.mongodb.net/"
client = MongoClient(conn_str)

# Use exact database name and collection
db = client['attendancedb']
collection = db['records']

# Print all records
print("📄 Current attendance records in MongoDB:")
for doc in collection.find():
    print(doc)
