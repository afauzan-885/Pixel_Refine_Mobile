package org.pixelrefine.mobile.data

/**
 * Repository for batch data access.
 * Handles all database operations related to batch_process and batch_process_image tables.
 * 100% mirror of desktop BatchRepository.
 */
class BatchRepository(dbPath: String) : BaseRepository(dbPath) {

    val imageRepo = ImageRepository(dbPath)

    init {
        addColumnIfNotExists("batch_process", "order_index", "INTEGER DEFAULT 0")
    }

    fun create(batchName: String): Long? {
        return try {
            val maxOrderResult = executeQuery("SELECT MAX(order_index) FROM batch_process", fetchOne = true)
            val nextOrder = ((maxOrderResult?.firstOrNull() as? Number)?.toInt()?.plus(1)) ?: 1
            val batchId = executeUpdate(
                "INSERT INTO batch_process (batch_name, order_index) VALUES (?, ?)",
                listOf(batchName, nextOrder)
            )
            println("Batch '$batchName' created with ID: $batchId at order $nextOrder")
            batchId
        } catch (e: Exception) {
            println("Batch name '$batchName' already exists or error: ${e.message}")
            getIdByName(batchName)
        }
    }

    fun getById(batchId: Long): List<Any?>? {
        val result = executeQuery("SELECT id, batch_name FROM batch_process WHERE id = ?", listOf(batchId), fetchOne = true)
        return result.firstOrNull()
    }

    fun getIdByName(batchName: String): Long? {
        val result = executeQuery("SELECT id FROM batch_process WHERE batch_name = ?", listOf(batchName), fetchOne = true)
        return (result.firstOrNull()?.firstOrNull() as? Number)?.toLong()
    }

    fun getAll(): List<List<Any?>> {
        return executeQuery("SELECT id, batch_name FROM batch_process ORDER BY order_index ASC, id ASC")
    }

    fun updateBatchOrder(batchIds: List<Long>): Boolean {
        return try {
            val conn = java.sql.DriverManager.getConnection("jdbc:sqlite:$dbPath")
            try {
                conn.createStatement().execute("PRAGMA foreign_keys=ON")
                val ps = conn.prepareStatement("UPDATE batch_process SET order_index = ? WHERE id = ?")
                batchIds.forEachIndexed { index, batchId ->
                    ps.setInt(1, index)
                    ps.setLong(2, batchId)
                    ps.addBatch()
                }
                ps.executeBatch()
                ps.close()
                true
            } finally {
                conn.close()
            }
        } catch (e: Exception) {
            println("Error updating batch order: ${e.message}")
            false
        }
    }

    fun delete(batchId: Long): Long {
        val rows = executeUpdate("DELETE FROM batch_process WHERE id = ?", listOf(batchId))
        if (rows > 0) println("Batch ID $batchId deleted successfully")
        return rows
    }

    fun updateName(batchId: Long, newName: String): Long {
        return try {
            val rows = executeUpdate("UPDATE batch_process SET batch_name = ? WHERE id = ?", listOf(newName, batchId))
            if (rows > 0) println("Batch ID $batchId renamed to '$newName'")
            rows
        } catch (e: Exception) {
            println("Error updating batch name for ID $batchId: ${e.message}")
            0
        }
    }

    fun addImages(batchId: Long, imagePaths: List<String>): Int {
        if (imagePaths.isEmpty()) return 0

        var addedCount = 0
        try {
            val conn = java.sql.DriverManager.getConnection("jdbc:sqlite:$dbPath")
            try {
                conn.createStatement().execute("PRAGMA foreign_keys=ON")

                // Check if batch already has a reference
                val checkPs = conn.prepareStatement(
                    "SELECT 1 FROM batch_process_image WHERE batch_id = ? AND is_reference_batch = 1 LIMIT 1"
                )
                checkPs.setLong(1, batchId)
                val hasReference = checkPs.executeQuery().next()
                checkPs.close()

                var referenceSet = hasReference

                val insertPs = conn.prepareStatement(
                    "INSERT INTO batch_process_image (batch_id, image_id_batch, is_reference_batch) VALUES (?, ?, ?)"
                )
                val checkExistPs = conn.prepareStatement(
                    "SELECT 1 FROM batch_process_image WHERE batch_id = ? AND image_id_batch = ? LIMIT 1"
                )

                for (imagePath in imagePaths) {
                    val imageId = imageRepo.getOrCreate(imagePath)

                    // Check if already linked
                    checkExistPs.setLong(1, batchId)
                    checkExistPs.setLong(2, imageId)
                    if (checkExistPs.executeQuery().next()) continue

                    // Determine if this becomes reference
                    val isReference = if (!referenceSet) { referenceSet = true; 1 } else 0

                    insertPs.setLong(1, batchId)
                    insertPs.setLong(2, imageId)
                    insertPs.setInt(3, isReference)
                    insertPs.executeUpdate()
                    addedCount++
                }

                insertPs.close()
                checkExistPs.close()
            } finally {
                conn.close()
            }

            if (addedCount > 0) println("Bulk added $addedCount images to batch ID $batchId")
            return addedCount
        } catch (e: Exception) {
            println("Error in addImages: ${e.message}")
            return 0
        }
    }

    fun removeImages(batchId: Long, imagePaths: List<String>): Int {
        if (imagePaths.isEmpty()) return 0

        var removedCount = 0
        var wasReferenceRemoved = false

        try {
            val conn = java.sql.DriverManager.getConnection("jdbc:sqlite:$dbPath")
            try {
                conn.createStatement().execute("PRAGMA foreign_keys=ON")

                // Get image IDs from paths
                val placeholders = imagePaths.joinToString(",") { "?" }
                val selectPs = conn.prepareStatement("SELECT id FROM images WHERE path IN ($placeholders)")
                imagePaths.forEachIndexed { i, p -> selectPs.setString(i + 1, p) }
                val rs = selectPs.executeQuery()
                val imageIds = mutableListOf<Long>()
                while (rs.next()) imageIds.add(rs.getLong(1))
                rs.close()
                selectPs.close()

                if (imageIds.isEmpty()) return 0

                // Check if reference was among removed
                val idPlaceholders = imageIds.joinToString(",") { "?" }
                val checkRefPs = conn.prepareStatement(
                    "SELECT 1 FROM batch_process_image WHERE batch_id = ? AND is_reference_batch = 1 AND image_id_batch IN ($idPlaceholders)"
                )
                checkRefPs.setLong(1, batchId)
                imageIds.forEachIndexed { i, id -> checkRefPs.setLong(i + 2, id) }
                wasReferenceRemoved = checkRefPs.executeQuery().next()
                checkRefPs.close()

                // Delete in batch
                val deletePs = conn.prepareStatement(
                    "DELETE FROM batch_process_image WHERE batch_id = ? AND image_id_batch IN ($idPlaceholders)"
                )
                deletePs.setLong(1, batchId)
                imageIds.forEachIndexed { i, id -> deletePs.setLong(i + 2, id) }
                removedCount = deletePs.executeUpdate()
                deletePs.close()

                // Auto-promote new reference if needed
                if (wasReferenceRemoved && removedCount > 0) {
                    val newRefPs = conn.prepareStatement(
                        "SELECT id FROM batch_process_image WHERE batch_id = ? ORDER BY id LIMIT 1"
                    )
                    newRefPs.setLong(1, batchId)
                    val newRefRs = newRefPs.executeQuery()
                    if (newRefRs.next()) {
                        val newRefId = newRefRs.getLong(1)
                        newRefRs.close()
                        newRefPs.close()
                        val updatePs = conn.prepareStatement(
                            "UPDATE batch_process_image SET is_reference_batch = 1 WHERE id = ?"
                        )
                        updatePs.setLong(1, newRefId)
                        updatePs.executeUpdate()
                        updatePs.close()
                        println("New reference set for batch ID $batchId")
                    } else {
                        newRefRs.close()
                        newRefPs.close()
                    }
                }
            } finally {
                conn.close()
            }

            if (removedCount > 0) println("Bulk removed $removedCount images from batch ID $batchId")
            return removedCount
        } catch (e: Exception) {
            println("Error in removeImages: ${e.message}")
            return 0
        }
    }

    fun getBatchImages(batchId: Long): List<List<Any?>> {
        return executeQuery(
            """
            SELECT i.id, i.path, bpi.is_reference_batch
            FROM batch_process_image bpi
            JOIN images i ON bpi.image_id_batch = i.id
            WHERE bpi.batch_id = ?
            ORDER BY bpi.is_reference_batch DESC, bpi.id ASC
            """.trimIndent(),
            listOf(batchId)
        )
    }

    fun setReferenceImage(batchId: Long, imagePath: String): Boolean {
        val image = imageRepo.getByPath(imagePath) ?: return false
        val imageId = (image.first() as? Number)?.toLong() ?: return false

        if (!isImageInBatch(batchId, imageId)) return false

        executeUpdate("UPDATE batch_process_image SET is_reference_batch = 0 WHERE batch_id = ?", listOf(batchId))
        val rows = executeUpdate(
            "UPDATE batch_process_image SET is_reference_batch = 1 WHERE batch_id = ? AND image_id_batch = ?",
            listOf(batchId, imageId)
        )
        if (rows > 0) println("Image '$imagePath' set as reference for batch ID $batchId")
        return rows > 0
    }

    fun getReferenceImage(batchId: Long): List<Any?>? {
        val result = executeQuery(
            """
            SELECT i.id, i.path
            FROM batch_process_image bpi
            JOIN images i ON bpi.image_id_batch = i.id
            WHERE bpi.batch_id = ? AND bpi.is_reference_batch = 1
            """.trimIndent(),
            listOf(batchId),
            fetchOne = true
        )
        return result.firstOrNull()
    }

    fun isImageInBatch(batchId: Long, imageId: Long): Boolean {
        val result = executeQuery(
            "SELECT 1 FROM batch_process_image WHERE batch_id = ? AND image_id_batch = ?",
            listOf(batchId, imageId),
            fetchOne = true
        )
        return result.isNotEmpty()
    }

    fun isReferenceImage(batchId: Long, imageId: Long): Boolean {
        val result = executeQuery(
            "SELECT is_reference_batch FROM batch_process_image WHERE batch_id = ? AND image_id_batch = ?",
            listOf(batchId, imageId),
            fetchOne = true
        )
        return result.firstOrNull()?.firstOrNull() == 1
    }

    fun hasReferenceImage(batchId: Long): Boolean {
        val result = executeQuery(
            "SELECT 1 FROM batch_process_image WHERE batch_id = ? AND is_reference_batch = 1",
            listOf(batchId),
            fetchOne = true
        )
        return result.isNotEmpty()
    }

    fun count(): Int {
        val result = executeQuery("SELECT COUNT(*) FROM batch_process", fetchOne = true)
        return (result.firstOrNull()?.firstOrNull() as? Number)?.toInt() ?: 0
    }

    fun countImagesInBatch(batchId: Long): Int {
        val result = executeQuery(
            "SELECT COUNT(*) FROM batch_process_image WHERE batch_id = ?",
            listOf(batchId),
            fetchOne = true
        )
        return (result.firstOrNull()?.firstOrNull() as? Number)?.toInt() ?: 0
    }

    fun getAllWithImageCounts(): List<Triple<Long, String, Int>> {
        val rows = executeQuery(
            """
            SELECT bp.id, bp.batch_name,
                   (SELECT COUNT(*) FROM batch_process_image bpi WHERE bpi.batch_id = bp.id) AS image_count
            FROM batch_process bp
            ORDER BY bp.order_index ASC, bp.id ASC
            """.trimIndent()
        )
        return rows.map { r ->
            Triple(
                (r[0] as? Number)?.toLong() ?: 0L,
                r[1] as? String ?: "",
                (r[2] as? Number)?.toInt() ?: 0
            )
        }
    }

    fun getAllWithImages(): List<Triple<Long, String, List<Triple<Long, String, Boolean>>>> {
        val rows = executeQuery(
            """
            SELECT bp.id, bp.batch_name,
                   i.id AS image_id, i.path, bpi.is_reference_batch
            FROM batch_process bp
            LEFT JOIN batch_process_image bpi ON bpi.batch_id = bp.id
            LEFT JOIN images i ON i.id = bpi.image_id_batch
            ORDER BY bp.order_index ASC, bp.id ASC,
                     bpi.is_reference_batch DESC, bpi.id ASC
            """.trimIndent()
        )

        val grouped = mutableListOf<Triple<Long, String, MutableList<Triple<Long, String, Boolean>>>>()
        var currentId: Long? = null
        var currentName: String? = null
        var currentImages = mutableListOf<Triple<Long, String, Boolean>>()

        for (row in rows) {
            val batchId = (row[0] as? Number)?.toLong() ?: continue
            val batchName = row[1] as? String ?: continue
            val imageId = (row[2] as? Number)?.toLong()
            val path = row[3] as? String
            val isRef = row[4] == 1

            if (batchId != currentId) {
                if (currentId != null) {
                    grouped.add(Triple(currentId!!, currentName!!, currentImages))
                }
                currentId = batchId
                currentName = batchName
                currentImages = mutableListOf()
            }
            if (imageId != null && path != null) {
                currentImages.add(Triple(imageId, path, isRef))
            }
        }
        if (currentId != null) {
            grouped.add(Triple(currentId!!, currentName!!, currentImages))
        }
        return grouped
    }
}
