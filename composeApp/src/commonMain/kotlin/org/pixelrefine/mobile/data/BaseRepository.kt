package org.pixelrefine.mobile.data

import java.sql.Connection
import java.sql.DriverManager
import java.sql.SQLException

/**
 * Base class for all repositories.
 * Provides database connection management and common operations.
 * 100% mirror of desktop BaseRepository.
 */
open class BaseRepository(val dbPath: String) {

    private fun getConnection(): Connection {
        val conn = DriverManager.getConnection("jdbc:sqlite:$dbPath")
        conn.createStatement().execute("PRAGMA journal_mode=WAL")
        conn.createStatement().execute("PRAGMA foreign_keys=ON")
        return conn
    }

    /**
     * Execute a SELECT query and return results.
     */
    fun executeQuery(query: String, params: List<Any> = emptyList(), fetchOne: Boolean = false): List<List<Any?>> {
        val conn = getConnection()
        return try {
            val ps = conn.prepareStatement(query)
            params.forEachIndexed { i, p -> ps.setObject(i + 1, p) }
            val rs = ps.executeQuery()
            val results = mutableListOf<List<Any?>>()
            val meta = rs.metaData
            val colCount = meta.columnCount
            while (rs.next()) {
                val row = (1..colCount).map { rs.getObject(it) }
                results.add(row)
            }
            rs.close()
            ps.close()
            if (fetchOne) results.take(1) else results
        } catch (e: SQLException) {
            println("Database query error in ${this::class.simpleName}: ${e.message}")
            throw e
        } finally {
            conn.close()
        }
    }

    /**
     * Execute an INSERT, UPDATE, or DELETE query.
     * Returns last inserted row ID for INSERT, affected rows for UPDATE/DELETE.
     */
    fun executeUpdate(query: String, params: List<Any> = emptyList()): Long {
        val conn = getConnection()
        return try {
            val ps = conn.prepareStatement(query, java.sql.Statement.RETURN_GENERATED_KEYS)
            params.forEachIndexed { i, p -> ps.setObject(i + 1, p) }
            ps.executeUpdate()
            val rs = ps.generatedKeys
            val result = if (rs.next()) rs.getLong(1) else ps.updateCount.toLong()
            rs.close()
            ps.close()
            result
        } catch (e: SQLException) {
            println("Database update error in ${this::class.simpleName}: ${e.message}")
            throw e
        } finally {
            conn.close()
        }
    }

    /**
     * Check if a table exists in the database.
     */
    fun tableExists(tableName: String): Boolean {
        val query = "SELECT name FROM sqlite_master WHERE type='table' AND name=?"
        val result = executeQuery(query, listOf(tableName), fetchOne = true)
        return result.isNotEmpty()
    }

    /**
     * Check if a column exists in a table.
     */
    fun columnExists(tableName: String, columnName: String): Boolean {
        val query = "PRAGMA table_info($tableName)"
        val columns = executeQuery(query)
        return columns.any { it.getOrNull(1) == columnName }
    }

    /**
     * Add a column to a table if it doesn't exist.
     */
    fun addColumnIfNotExists(tableName: String, columnName: String, columnDef: String): Boolean {
        if (!columnExists(tableName, columnName)) {
            executeUpdate("ALTER TABLE $tableName ADD COLUMN $columnName $columnDef")
            println("Added column '$columnName' to table '$tableName'")
            return true
        }
        return false
    }
}
