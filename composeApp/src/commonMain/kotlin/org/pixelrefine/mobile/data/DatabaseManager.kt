package org.pixelrefine.mobile.data

import java.io.File
import java.sql.Connection
import java.sql.DriverManager
import java.sql.SQLException

/**
 * Manages interactions with the SQLite database for storing and retrieving
 * image paths for single and batch processing.
 * 100% mirror of desktop DatabaseManager.
 */
class DatabaseManager(val dbPath: String) {

    init {
        createDatabase()
    }

    private fun _getConnection(): Connection {
        return try {
            val conn = DriverManager.getConnection("jdbc:sqlite:$dbPath")

            // --- OPTIMASI ---
            conn.createStatement().execute("PRAGMA journal_mode=WAL")
            conn.createStatement().execute("PRAGMA synchronous=NORMAL")
            conn.createStatement().execute("PRAGMA cache_size=-64000")
            conn.createStatement().execute("PRAGMA foreign_keys=ON")

            conn
        } catch (e: SQLException) {
            println("Database connection error to $dbPath: ${e.message}")
            throw e
        }
    }

    private fun addColumnIfNotExists(
        conn: Connection,
        tableName: String,
        columnName: String,
        columnDef: String,
    ) {
        val rs = conn.createStatement().executeQuery("PRAGMA table_info($tableName)")
        val columns = mutableListOf<String>()
        while (rs.next()) {
            columns.add(rs.getString("name"))
        }
        rs.close()
        if (columnName !in columns) {
            try {
                conn.createStatement().execute(
                    "ALTER TABLE $tableName ADD COLUMN $columnName $columnDef"
                )
            } catch (_: SQLException) { }
        }
    }

    fun createDatabase() {
        val dbFile = File(dbPath)
        val isNew = !dbFile.exists()

        if (isNew) {
            println("Database not found. Creating database...")
            dbFile.parentFile?.mkdirs()
        }

        val conn = _getConnection()
        try {
            val stmt = conn.createStatement()

            // images
            if (!tableExists(conn, "images")) {
                stmt.executeUpdate(
                    """
                    CREATE TABLE images (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        path TEXT NOT NULL UNIQUE
                    )
                    """.trimIndent()
                )
                println("Table 'images' created.")
            }

            // single_process_image
            if (!tableExists(conn, "single_process_image")) {
                stmt.executeUpdate(
                    """
                    CREATE TABLE single_process_image (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        image_id_single INTEGER NOT NULL UNIQUE,
                        is_reference INTEGER NOT NULL DEFAULT 0,
                        FOREIGN KEY (image_id_single) REFERENCES images (id) ON DELETE CASCADE
                    )
                    """.trimIndent()
                )
                println("Table 'single_process_image' created.")
            } else {
                addColumnIfNotExists(conn, "single_process_image", "is_reference", "INTEGER NOT NULL DEFAULT 0")
            }

            // batch_process
            if (!tableExists(conn, "batch_process")) {
                stmt.executeUpdate(
                    """
                    CREATE TABLE batch_process (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        batch_name TEXT NOT NULL UNIQUE
                    )
                    """.trimIndent()
                )
                println("Table 'batch_process' created.")
            }

            // batch_process_image
            if (!tableExists(conn, "batch_process_image")) {
                stmt.executeUpdate(
                    """
                    CREATE TABLE batch_process_image (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        batch_id INTEGER NOT NULL,
                        image_id_batch INTEGER NOT NULL,
                        is_reference_batch INTEGER NOT NULL DEFAULT 0,
                        FOREIGN KEY (batch_id) REFERENCES batch_process(id) ON DELETE CASCADE,
                        FOREIGN KEY (image_id_batch) REFERENCES images(id) ON DELETE CASCADE,
                        UNIQUE(batch_id, image_id_batch)
                    )
                    """.trimIndent()
                )
                println("Table 'batch_process_image' created.")
            } else {
                addColumnIfNotExists(conn, "batch_process_image", "is_reference_batch", "INTEGER NOT NULL DEFAULT 0")
            }

            // Enable foreign keys for this connection
            conn.createStatement().execute("PRAGMA foreign_keys=ON")

        } finally {
            conn.close()
        }
    }

    private fun tableExists(conn: Connection, tableName: String): Boolean {
        val rs = conn.createStatement().executeQuery(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='$tableName'"
        )
        val exists = rs.next()
        rs.close()
        return exists
    }
}
