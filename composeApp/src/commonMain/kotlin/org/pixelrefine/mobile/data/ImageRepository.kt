package org.pixelrefine.mobile.data

/**
 * Repository for image data access.
 * Handles all database operations related to images table.
 * 100% mirror of desktop ImageRepository.
 */
class ImageRepository(dbPath: String) : BaseRepository(dbPath) {

    fun getOrCreate(path: String): Long {
        val existing = getByPath(path)
        if (existing != null) return existing.first() as Long
        return executeUpdate("INSERT INTO images (path) VALUES (?)", listOf(path))
    }

    fun getById(imageId: Long): List<Any?>? {
        val result = executeQuery("SELECT id, path FROM images WHERE id = ?", listOf(imageId), fetchOne = true)
        return result.firstOrNull()
    }

    fun getByPath(path: String): List<Any?>? {
        val result = executeQuery("SELECT id, path FROM images WHERE path = ?", listOf(path), fetchOne = true)
        return result.firstOrNull()
    }

    fun getAll(): List<List<Any?>> {
        return executeQuery("SELECT id, path FROM images")
    }

    fun delete(imageId: Long): Long {
        return executeUpdate("DELETE FROM images WHERE id = ?", listOf(imageId))
    }

    fun deleteByPath(path: String): Long {
        return executeUpdate("DELETE FROM images WHERE path = ?", listOf(path))
    }

    fun exists(path: String): Boolean {
        return getByPath(path) != null
    }

    fun count(): Int {
        val result = executeQuery("SELECT COUNT(*) FROM images", fetchOne = true)
        return (result.firstOrNull()?.firstOrNull() as? Number)?.toInt() ?: 0
    }
}
